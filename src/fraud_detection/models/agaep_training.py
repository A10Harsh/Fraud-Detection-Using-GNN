"""Bounded alternating AGAEP-HGNN optimization on temporal seed-local batches."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

import torch
from torch_geometric.data import Batch

from fraud_detection.models.agaep_contract import AGAEPContractError
from fraud_detection.models.agaep_generator import (
    build_generator_candidates,
    hgnn_entity_states,
)
from fraud_detection.models.agaep_perturbation import sample_perturbed_edges
from fraud_detection.models.agaep_training_config import validate_agaep_training_config
from fraud_detection.models.hgnn_objective import seed_loss
from fraud_detection.models.minibatch import SeedBatch

if TYPE_CHECKING:
    from collections.abc import Mapping

    from fraud_detection.graph.architecture import GraphArchitecture
    from fraud_detection.models.agaep_generator import (
        EdgeTypeAttentionGenerator,
        GeneratorCandidates,
        GeneratorScores,
    )
    from fraud_detection.models.agaep_training_config import AGAEPTrainingConfig
    from fraud_detection.models.hgnn import HGNN


@dataclass(frozen=True)
class AdversarialStep:
    """Observed seed-only losses and gradient/budget diagnostics for one batch."""

    classification_loss: float
    perturbed_loss: float
    generator_loss: float
    discriminator_loss: float
    generator_gradient_norm: float
    discriminator_gradient_norm: float
    candidate_edges: int
    removed_edges: int
    perturbation_rate: float


def budget_penalty(
    scores: GeneratorScores, candidates: GeneratorCandidates, fraction: float
) -> torch.Tensor:
    """Mean squared excess expected removal rate over nonempty seed components.

    The hard mask already respects the cap. This smooth auxiliary discourages
    policy probabilities that would repeatedly demand more removals than allowed.
    """
    values = []
    for component in range(len(candidates.seed_references)):
        probabilities = torch.cat(
            [
                scores.keep_probabilities[name][indices == component]
                for name, indices in candidates.edge_components.items()
            ]
        )
        if probabilities.numel():
            values.append(torch.relu((1 - probabilities).mean() - fraction).square())
    if not values:
        return scores.attention.sum() * 0
    return torch.stack(values).mean()


def _loss(
    logits: torch.Tensor, labels: torch.Tensor, config: AGAEPTrainingConfig
) -> torch.Tensor:
    if logits.shape != labels.shape or not torch.isfinite(logits).all():
        raise AGAEPContractError("Non-finite or misaligned seed logits")
    value = seed_loss(
        logits,
        labels,
        objective=config.loss,
        positive_weight=None,
        focal_alpha=config.focal_alpha,
        focal_gamma=config.focal_gamma,
    )
    if not torch.isfinite(value):
        raise AGAEPContractError("Non-finite seed classification loss")
    return value


def _clip(module: torch.nn.Module, maximum: float) -> float:
    if any(
        parameter.grad is not None and not torch.isfinite(parameter.grad).all()
        for parameter in module.parameters()
    ):
        raise AGAEPContractError("Non-finite adversarial parameter gradient")
    norm = torch.nn.utils.clip_grad_norm_(
        module.parameters(), maximum, error_if_nonfinite=True
    )
    if not torch.isfinite(norm):
        raise AGAEPContractError("Non-finite adversarial gradient norm")
    return float(norm)


def _scores(
    discriminator: HGNN,
    generator: EdgeTypeAttentionGenerator,
    graph: Batch,
    candidates: GeneratorCandidates,
) -> GeneratorScores:
    # Historical discriminator states are detached as specified in Phase 8A.
    with torch.no_grad():
        states = discriminator(graph, candidates.seed_indices).transaction_embeddings
        entities = hgnn_entity_states(discriminator, graph)
    return generator(graph, candidates, states, entities)


def alternating_step(
    discriminator: HGNN,
    generator: EdgeTypeAttentionGenerator,
    batch: SeedBatch,
    architecture: GraphArchitecture,
    entity_counts: Mapping[str, int],
    config: AGAEPTrainingConfig,
    discriminator_optimizer: torch.optim.Optimizer,
    generator_optimizer: torch.optim.Optimizer,
    *,
    random_seed: int,
    device: torch.device,
) -> AdversarialStep:
    """Maximize perturbed seed loss in G, then minimize clean+perturbed loss in D.

    Graph components and candidate positions are validated before either update.
    Generator labels are used only in the final adversarial scalar, never its input.
    """
    validate_agaep_training_config(
        {"version": 1, "status": "experimental_unselected", **asdict(config)}
    )
    if batch.labels is None or batch.labels.shape != (len(batch.seed_references),):
        raise AGAEPContractError("Adversarial training needs seed-only labels")
    graph = batch.graph.to(device)
    labels = batch.labels.to(device)
    candidates = build_generator_candidates(
        graph, batch.samples, architecture, entity_counts, discriminator.feature_dim
    )
    if candidates.seed_references != batch.seed_references:
        raise AGAEPContractError("Sampled seed provenance changed")
    candidate_total = sum(
        indices.numel() for indices in candidates.edge_positions.values()
    )
    generator_norms = []
    generator_losses = []
    try:
        discriminator_optimizer.zero_grad(set_to_none=True)
        for parameter in discriminator.parameters():
            parameter.requires_grad_(False)
        discriminator.eval()
        generator.train()
        if candidate_total and config.max_removed_fraction > 0:
            for step in range(config.generator_steps_per_batch):
                generator_optimizer.zero_grad(set_to_none=True)
                scores = _scores(discriminator, generator, graph, candidates)
                perturbed = sample_perturbed_edges(
                    graph,
                    candidates,
                    scores,
                    architecture,
                    entity_counts,
                    discriminator.feature_dim,
                    max_removed_fraction=config.max_removed_fraction,
                    random_seed=random_seed + step,
                )
                logits = discriminator(
                    graph, candidates.seed_indices, edge_weights=perturbed.edge_weights
                ).logits
                # Negative sign makes descent on G increase D's seed loss.
                generator_loss = -_loss(logits, labels, config) + (
                    config.budget_penalty_weight
                    * budget_penalty(scores, candidates, config.max_removed_fraction)
                )
                if not torch.isfinite(generator_loss):
                    raise AGAEPContractError("Non-finite generator objective")
                generator_loss.backward()
                gradient_norm = _clip(generator, config.gradient_clip_norm)
                generator_norms.append(gradient_norm)
                # A zero hard budget can leave only zero surrogate gradients;
                # AdamW must not decay G in a nominally skipped update.
                if gradient_norm > 0:
                    generator_optimizer.step()
                generator_losses.append(float(generator_loss.detach()))
        generator_optimizer.zero_grad(set_to_none=True)
        for parameter in discriminator.parameters():
            parameter.requires_grad_(True)
        for parameter in generator.parameters():
            parameter.requires_grad_(False)
        discriminator.train()
        generator.eval()
        discriminator_optimizer.zero_grad(set_to_none=True)
        scores = _scores(discriminator, generator, graph, candidates)
        with torch.no_grad():
            perturbed = sample_perturbed_edges(
                graph,
                candidates,
                scores,
                architecture,
                entity_counts,
                discriminator.feature_dim,
                max_removed_fraction=config.max_removed_fraction,
                random_seed=random_seed + config.generator_steps_per_batch,
            )
        clean_logits = discriminator(graph, candidates.seed_indices).logits
        changed_logits = discriminator(
            graph, candidates.seed_indices, edge_weights=perturbed.edge_weights
        ).logits
        clean_loss = _loss(clean_logits, labels, config)
        changed_loss = _loss(changed_logits, labels, config)
        discriminator_loss = clean_loss + config.adversarial_weight * changed_loss
        if not torch.isfinite(discriminator_loss):
            raise AGAEPContractError("Non-finite discriminator objective")
        discriminator_loss.backward()
        discriminator_norm = _clip(discriminator, config.gradient_clip_norm)
        discriminator_optimizer.step()
    finally:
        for parameter in discriminator.parameters():
            parameter.requires_grad_(True)
        for parameter in generator.parameters():
            parameter.requires_grad_(True)
    removed = sum(perturbed.removed_counts)
    return AdversarialStep(
        float(clean_loss.detach()),
        float(changed_loss.detach()),
        sum(generator_losses) / len(generator_losses) if generator_losses else 0.0,
        float(discriminator_loss.detach()),
        sum(generator_norms) / len(generator_norms) if generator_norms else 0.0,
        discriminator_norm,
        candidate_total,
        removed,
        removed / candidate_total if candidate_total else 0.0,
    )
