"""Natural-seed adversarial fitting with chronological validation replay."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from fraud_detection.models.agaep_checkpoint import (
    load_adversarial_checkpoint,
    load_supervised_discriminator,
    save_adversarial_checkpoint,
)
from fraud_detection.models.agaep_contract import AGAEPContractError
from fraud_detection.models.agaep_training import alternating_step
from fraud_detection.models.agaep_training_config import validate_agaep_training_config
from fraud_detection.models.hgnn_objective import select_training_seeds
from fraud_detection.models.hgnn_training import (
    evaluate_chronological_validation,
    select_device,
)
from fraud_detection.models.hgnn_training_config import HGNNTrainingConfig
from fraud_detection.models.minibatch import iter_training_batches

if TYPE_CHECKING:
    from collections.abc import Mapping

    from fraud_detection.graph.architecture import GraphArchitecture
    from fraud_detection.graph.sampling import TemporalNeighborSampler
    from fraud_detection.models.agaep_generator import EdgeTypeAttentionGenerator
    from fraud_detection.models.agaep_training_config import AGAEPTrainingConfig
    from fraud_detection.models.hgnn import HGNN
    from fraud_detection.models.hgnn_validation_data import ValidationInputs


def _validation_config(config: AGAEPTrainingConfig) -> HGNNTrainingConfig:
    """Reuse Phase 7D's frozen chronological evaluator without balanced seeds."""
    return HGNNTrainingConfig(
        config.feature_variant,
        config.fanout_profile,
        config.hops,
        config.batch_size,
        config.epochs,
        "natural",
        config.loss,
        config.focal_alpha,
        config.focal_gamma,
        config.discriminator_learning_rate,
        config.weight_decay,
        config.gradient_clip_norm,
        0.5,
        1,
        config.early_stopping_patience,
        config.random_seed,
        config.device,
    )


def fit_agaep(
    discriminator: HGNN,
    generator: EdgeTypeAttentionGenerator,
    sampler: TemporalNeighborSampler,
    architecture: GraphArchitecture,
    entity_counts: Mapping[str, int],
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    train_references: list[int],
    validation: ValidationInputs,
    config: AGAEPTrainingConfig,
    output_dir: Path,
    *,
    fingerprint: str,
    supervised_checkpoint: Path | None = None,
    supervised_fingerprint: str | None = None,
    resume: bool = False,
) -> dict[str, object]:
    """Fit bounded natural seeds; select a preserved E3/E4 checkpoint by clean AP."""
    validate_agaep_training_config(
        {"version": 1, "status": "experimental_unselected", **asdict(config)}
    )
    if (
        not train_references
        or len(set(train_references)) != len(train_references)
        or min(train_references) < 0
        or max(train_references) >= sampler.index.training_count
        or train_features.shape
        != (sampler.index.training_count, discriminator.feature_dim)
        or train_labels.shape != (sampler.index.training_count,)
        or train_labels.dtype != torch.long
        or not torch.all((train_labels == 0) | (train_labels == 1))
        or validation.base_reference != sampler.index.training_count
        or validation.training_sha256 not in fingerprint
        or not torch.equal(
            validation.feature_rows[: sampler.index.training_count], train_features
        )
        or sampler.profile.name != config.fanout_profile
        or len(validation.feature_names) != discriminator.feature_dim
        or dict(entity_counts) != discriminator.entity_counts
        or generator.hidden_dim != discriminator.config.hidden_dim
        or config.feature_variant
        != ("initial" if discriminator.feature_dim == 6 else "expanded")
    ):
        raise AGAEPContractError(
            "AGAEP training alignment, sampler or provenance changed"
        )
    if supervised_fingerprint is None:
        raise AGAEPContractError("Supervised baseline fingerprint is required")
    if resume and supervised_checkpoint is not None:
        raise AGAEPContractError("Resume and supervised initialization are exclusive")
    if not resume and supervised_checkpoint is None:
        raise AGAEPContractError("Preserved supervised checkpoint is required")
    stable = asdict(config)
    stable.pop("epochs")
    run_fingerprint = hashlib.sha256(
        json.dumps(
            {
                "external": fingerprint,
                "training": stable,
                "discriminator_architecture": asdict(discriminator.config),
                "entity_counts": dict(entity_counts),
                "relation_types": architecture.edge_types,
                "generator_hidden_dim": generator.hidden_dim,
                "generator_temperature": generator.temperature,
                "training_references": train_references,
                "validation_ids": [
                    seed.transaction_id
                    for group in validation.tied_batches
                    for seed in group
                ],
                "feature_names": validation.feature_names,
                "supervised_fingerprint": supervised_fingerprint,
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    device = select_device(config.device)
    discriminator.to(device)
    generator.to(device)
    if not resume:
        load_supervised_discriminator(
            supervised_checkpoint,
            discriminator,
            fingerprint=supervised_fingerprint,
            device=device,
        )
    discriminator_optimizer = torch.optim.AdamW(
        discriminator.parameters(),
        lr=config.discriminator_learning_rate,
        weight_decay=config.weight_decay,
    )
    generator_optimizer = torch.optim.AdamW(
        generator.parameters(),
        lr=config.generator_learning_rate,
        weight_decay=config.weight_decay,
    )
    latest = output_dir / "latest.pt"
    best = output_dir / "best.pt"
    history: list[dict[str, object]] = []
    start_epoch, best_epoch, best_ap = 0, 0, -math.inf
    if resume:
        state = load_adversarial_checkpoint(
            latest,
            discriminator,
            generator,
            discriminator_optimizer,
            generator_optimizer,
            fingerprint=run_fingerprint,
            device=device,
        )
        start_epoch, best_epoch, best_ap = (
            int(state["epoch"]),
            int(state["best_epoch"]),
            float(state["best_ap"]),
        )
        history = list(state["history"])
    for epoch in range(start_epoch + 1, config.epochs + 1):
        selected = select_training_seeds(
            train_labels,
            train_references,
            strategy="natural",
            random_seed=config.random_seed + epoch,
        )
        steps = []
        for batch_number, batch in enumerate(
            iter_training_batches(
                sampler,
                selected,
                train_features,
                train_labels,
                architecture,
                batch_size=config.batch_size,
                hops=config.hops,
            )
        ):
            steps.append(
                (
                    alternating_step(
                        discriminator,
                        generator,
                        batch,
                        architecture,
                        entity_counts,
                        config,
                        discriminator_optimizer,
                        generator_optimizer,
                        random_seed=config.random_seed
                        + epoch * 1_000_003
                        + batch_number,
                        device=device,
                    ),
                    len(batch.seed_references),
                )
            )
        measured = evaluate_chronological_validation(
            discriminator,
            sampler,
            architecture,
            validation,
            _validation_config(config),
            device,
            None,
        )
        ap = float(measured["average_precision"])
        if not math.isfinite(ap):
            raise AGAEPContractError("Non-finite chronological validation AP")
        improved = ap > best_ap
        if improved:
            best_epoch, best_ap = epoch, ap
        aggregate = {
            key: sum(getattr(step, key) * count for step, count in steps)
            / len(selected)
            for key in (
                "classification_loss",
                "perturbed_loss",
                "generator_loss",
                "discriminator_loss",
                "generator_gradient_norm",
                "discriminator_gradient_norm",
            )
        }
        aggregate["candidate_edges"] = sum(step.candidate_edges for step, _ in steps)
        aggregate["removed_edges"] = sum(step.removed_edges for step, _ in steps)
        aggregate["perturbation_rate"] = (
            aggregate["removed_edges"] / aggregate["candidate_edges"]
            if aggregate["candidate_edges"]
            else 0.0
        )
        history.append(
            {
                "epoch": epoch,
                "train": aggregate,
                "validation": measured,
                "training_seeds": len(selected),
                "seed_strategy": "natural",
            }
        )
        arguments = dict(
            epoch=epoch,
            best_epoch=best_epoch,
            best_ap=best_ap,
            history=history,
            fingerprint=run_fingerprint,
        )
        save_adversarial_checkpoint(
            latest,
            discriminator,
            generator,
            discriminator_optimizer,
            generator_optimizer,
            **arguments,
        )
        if improved:
            save_adversarial_checkpoint(
                best,
                discriminator,
                generator,
                discriminator_optimizer,
                generator_optimizer,
                **arguments,
            )
        if epoch - best_epoch >= config.early_stopping_patience:
            break
    if best_epoch == 0:
        raise AGAEPContractError("No adversarial validation checkpoint selected")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    load_adversarial_checkpoint(
        best,
        discriminator,
        generator,
        discriminator_optimizer,
        generator_optimizer,
        fingerprint=run_fingerprint,
        device=device,
    )
    return {
        "best_epoch": best_epoch,
        "best_validation_ap": best_ap,
        "history": tuple(history),
        "best_checkpoint": best,
        "latest_checkpoint": latest,
        "fingerprint": run_fingerprint,
    }
