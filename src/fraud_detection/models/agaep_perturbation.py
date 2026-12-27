"""Paired straight-through edge gates on validated temporal seed-local graphs."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from math import floor, isfinite

import torch
from torch_geometric.data import Batch

from fraud_detection.graph.architecture import EdgeType, GraphArchitecture
from fraud_detection.models.agaep_contract import AGAEPContractError
from fraud_detection.models.agaep_generator import GeneratorCandidates, GeneratorScores
from fraud_detection.models.hgnn import (
    HGNNContractError,
    validate_hgnn_edge_weights,
    validate_hgnn_input,
)


@dataclass(frozen=True)
class PerturbedEdges:
    """Differentiable typed weights and detached budget diagnostics."""

    edge_weights: dict[EdgeType, torch.Tensor]  # one [E_r] tensor per paired type
    candidate_counts: tuple[int, ...]  # per independent seed component
    removed_counts: tuple[int, ...]  # per independent seed component
    hard_keep: dict[str, torch.Tensor]  # detached candidate decisions [C_r]


def identity_edge_weights(
    graph: Batch, architecture: GraphArchitecture
) -> dict[EdgeType, torch.Tensor]:
    """Give every existing edge weight one, sharing forward/reverse tensors."""
    result = {}
    for entity in architecture.entities:
        name = entity.node_type
        forward = ("txn", f"has_{name}", name)
        reverse = (name, f"rev_has_{name}", "txn")
        weights = graph["txn"].x.new_ones(graph[forward].edge_index.shape[1])
        result[forward] = weights
        result[reverse] = weights
    return result


def _component_generator(
    random_seed: int, seed_reference: int, device: torch.device
) -> torch.Generator:
    """Keep one seed's draw unchanged when unrelated seeds join or reorder a batch."""
    digest = hashlib.blake2b(
        f"{random_seed}:{seed_reference}".encode(), digest_size=8
    ).digest()
    generator = torch.Generator(device=device)
    generator.manual_seed(int.from_bytes(digest, "little") % (2**63))
    return generator


def _projected_straight_through(
    probabilities: torch.Tensor, max_removed: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample Bernoulli keep gates, cap removals, and retain ST score gradients."""
    if max_removed == 0:
        ones = torch.ones_like(probabilities)
        return ones, ones.detach()
    draws = torch.rand(
        probabilities.shape,
        dtype=probabilities.dtype,
        device=probabilities.device,
        generator=generator,
    )
    hard = (draws < probabilities).to(probabilities.dtype)
    dropped = torch.nonzero(hard == 0).flatten()
    if dropped.numel() > max_removed:
        # Lowest keep probabilities win the constrained removal slots. Stable
        # sorting resolves ties in the canonical typed-edge order.
        ranking = torch.argsort(probabilities[dropped], stable=True)
        hard = torch.ones_like(hard)
        hard[dropped[ranking[:max_removed]]] = 0
    surrogate = (hard - probabilities).detach() + probabilities
    return surrogate, hard.detach()


def _check_candidates(
    graph: Batch,
    candidates: GeneratorCandidates,
    scores: GeneratorScores,
    architecture: GraphArchitecture,
) -> None:
    """Recheck temporal provenance before converting scores to edge weights."""
    names = tuple(entity.node_type for entity in architecture.entities)
    node_count = graph["txn"].num_nodes
    batch_size = graph.num_graphs
    if (
        candidates.seed_indices.shape != (batch_size,)
        or not torch.equal(candidates.seed_indices, graph["txn"].ptr[:-1])
        or len(candidates.seed_references) != batch_size
        or len(set(candidates.seed_references)) != batch_size
        or candidates.seed_offsets.shape != (batch_size,)
        or candidates.transaction_offsets.shape != (node_count,)
        or candidates.seed_offsets.dtype != torch.long
        or candidates.transaction_offsets.dtype != torch.long
        or candidates.seed_offsets.device != graph["txn"].x.device
        or candidates.transaction_offsets.device != graph["txn"].x.device
        or not torch.equal(
            candidates.transaction_offsets[candidates.seed_indices],
            candidates.seed_offsets,
        )
        or set(candidates.edge_positions) != set(names)
        or set(candidates.edge_components) != set(names)
        or set(scores.keep_probabilities) != set(names)
    ):
        raise AGAEPContractError("Perturbation candidate metadata changed")
    for name in names:
        forward = graph[("txn", f"has_{name}", name)].edge_index
        positions = candidates.edge_positions[name]
        components = candidates.edge_components[name]
        probabilities = scores.keep_probabilities[name]
        all_components = graph["txn"].batch[forward[0]]
        expected = torch.nonzero(
            forward[0] != candidates.seed_indices[all_components]
        ).flatten()
        if (
            positions.dtype != torch.long
            or components.dtype != torch.long
            or positions.device != forward.device
            or components.device != forward.device
            or not torch.equal(positions, expected)
            or not torch.equal(components, all_components[expected])
            or probabilities.shape != positions.shape
            or probabilities.device != forward.device
            or probabilities.dtype != graph["txn"].x.dtype
            or not torch.isfinite(probabilities).all()
            or torch.any((probabilities < 0) | (probabilities > 1))
            or torch.any(
                candidates.transaction_offsets[forward[0, positions]]
                >= candidates.seed_offsets[components]
            )
        ):
            raise AGAEPContractError(f"{name}: invalid or time-ineligible candidate")


def sample_perturbed_edges(
    graph: Batch,
    candidates: GeneratorCandidates,
    scores: GeneratorScores,
    architecture: GraphArchitecture,
    entity_counts: Mapping[str, int],
    feature_dim: int,
    *,
    max_removed_fraction: float,
    random_seed: int,
) -> PerturbedEdges:
    """Return paired typed ST gates without mutating the structural graph.

    A per-seed cap floors `fraction * candidate_count`. Bernoulli drops beyond
    the cap are projected to the lowest keep probabilities. The straight-through
    derivative is a surrogate and does not differentiate the projection itself.
    """
    if (
        isinstance(max_removed_fraction, bool)
        or not isinstance(max_removed_fraction, (int, float))
        or not isfinite(max_removed_fraction)
        or not 0 <= max_removed_fraction <= 1
        or not isinstance(random_seed, int)
        or isinstance(random_seed, bool)
        or random_seed < 0
        or not isinstance(graph, Batch)
    ):
        raise AGAEPContractError(
            "Perturbation needs a finite budget and nonnegative seed"
        )
    try:
        validate_hgnn_input(graph, architecture, entity_counts, feature_dim)
    except HGNNContractError as error:
        raise AGAEPContractError(str(error)) from error
    _check_candidates(graph, candidates, scores, architecture)
    names = tuple(entity.node_type for entity in architecture.entities)
    gates = {name: torch.ones_like(scores.keep_probabilities[name]) for name in names}
    hard_keep = {
        name: torch.ones_like(scores.keep_probabilities[name]) for name in names
    }
    candidate_counts = []
    removed_counts = []
    for component, reference in enumerate(candidates.seed_references):
        slices = [
            (
                name,
                torch.nonzero(candidates.edge_components[name] == component).flatten(),
            )
            for name in names
        ]
        probabilities = torch.cat(
            [scores.keep_probabilities[name][indices] for name, indices in slices]
        )
        count = probabilities.numel()
        candidate_counts.append(count)
        if not count:
            removed_counts.append(0)
            continue
        max_removed = floor(max_removed_fraction * count)
        surrogate, hard = _projected_straight_through(
            probabilities,
            max_removed,
            _component_generator(random_seed, reference, probabilities.device),
        )
        removed_counts.append(int((hard == 0).sum().item()))
        cursor = 0
        for name, indices in slices:
            length = indices.numel()
            if length:
                gates[name] = gates[name].index_copy(
                    0, indices, surrogate[cursor : cursor + length]
                )
                hard_keep[name] = hard_keep[name].index_copy(
                    0, indices, hard[cursor : cursor + length]
                )
            cursor += length
    weights = identity_edge_weights(graph, architecture)
    for name in names:
        forward = ("txn", f"has_{name}", name)
        reverse = (name, f"rev_has_{name}", "txn")
        paired = weights[forward].index_copy(
            0, candidates.edge_positions[name], gates[name]
        )
        weights[forward] = paired
        weights[reverse] = paired
    validate_hgnn_edge_weights(graph, architecture, weights)
    return PerturbedEdges(
        weights,
        tuple(candidate_counts),
        tuple(removed_counts),
        {name: value.detach() for name, value in hard_keep.items()},
    )
