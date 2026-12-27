"""Disconnected PyG batches of independently sampled temporal seed views."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch_geometric.data import Batch

from fraud_detection.models.hgnn import HGNNContractError, build_seed_graph

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from fraud_detection.graph.architecture import GraphArchitecture
    from fraud_detection.graph.sampling import (
        SampledNeighborhood,
        TemporalNeighborSampler,
    )
    from fraud_detection.graph.temporal_replay import (
        TemporalValidationReplay,
        ValidationSeed,
    )


@dataclass(frozen=True)
class SeedBatch:
    """Feature-only disconnected graph, seed rows and supervision sidecar."""

    graph: Batch
    seed_indices: torch.Tensor
    seed_references: tuple[int, ...]
    labels: torch.Tensor | None
    component_references: tuple[tuple[int, ...], ...]
    samples: tuple[SampledNeighborhood, ...]  # provenance for typed temporal candidates


def _assemble_batch(
    samples: Sequence[SampledNeighborhood],
    feature_rows: torch.Tensor,
    architecture: GraphArchitecture,
    labels: torch.Tensor | None,
) -> SeedBatch:
    """Gather reference-aligned rows before PyG offsets each local component."""
    if (
        not samples
        or feature_rows.ndim != 2
        or feature_rows.dtype != torch.float32
        or feature_rows.shape[1] not in {6, 10}
        or labels is not None
        and (labels.ndim != 1 or labels.shape[0] != feature_rows.shape[0])
    ):
        raise HGNNContractError("Batch needs aligned six/ten-feature rows and labels")
    graphs = []
    references = []
    components = []
    for sample in samples:
        neighborhood = sample.graph
        neighborhood.validate()
        indices = neighborhood.transaction_references
        if indices.min() < 0 or indices.max() >= feature_rows.shape[0]:
            raise HGNNContractError("Sampled reference exceeds aligned feature rows")
        local_features = feature_rows[
            torch.as_tensor(indices, device=feature_rows.device)
        ]
        graphs.append(build_seed_graph(neighborhood, local_features, architecture))
        references.append(int(neighborhood.seed_reference))
        components.append(tuple(int(value) for value in indices))
    if len(set(references)) != len(references):
        raise HGNNContractError("Batch seed references must be unique")
    graph = Batch.from_data_list(graphs)
    seed_indices = graph["txn"].ptr[:-1].clone()
    seed_labels = (
        labels[torch.tensor(references, dtype=torch.long, device=labels.device)]
        if labels is not None
        else None
    )
    if seed_labels is not None and (
        seed_labels.dtype != torch.long
        or torch.any((seed_labels != 0) & (seed_labels != 1))
    ):
        raise HGNNContractError("Seed labels must be binary int64 sidecar values")
    return SeedBatch(
        graph,
        seed_indices,
        tuple(references),
        seed_labels,
        tuple(components),
        tuple(samples),
    )


def build_training_batch(
    sampler: TemporalNeighborSampler,
    references: Sequence[int],
    feature_rows: torch.Tensor,
    labels: torch.Tensor,
    architecture: GraphArchitecture,
    *,
    batch_size: int,
    hops: int = 2,
) -> SeedBatch:
    """Sample unique training seeds and supervise only each local row zero."""
    if (
        batch_size <= 0
        or not references
        or len(references) > batch_size
        or len(set(references)) != len(references)
        or any(ref < 0 or ref >= sampler.index.training_count for ref in references)
        or feature_rows.shape[0] != sampler.index.training_count
    ):
        raise HGNNContractError(
            "Invalid training batch size, references or feature count"
        )
    samples = sampler.sample_training_batch(tuple(references), hops=hops)
    return _assemble_batch(samples, feature_rows, architecture, labels)


def iter_training_batches(
    sampler: TemporalNeighborSampler,
    references: Sequence[int],
    feature_rows: torch.Tensor,
    labels: torch.Tensor,
    architecture: GraphArchitecture,
    *,
    batch_size: int,
    hops: int = 2,
) -> Iterator[SeedBatch]:
    """Yield bounded chunks without storing every seed graph in memory."""
    if batch_size <= 0 or len(set(references)) != len(references):
        raise HGNNContractError("Batch size must be positive and seeds unique")
    for start in range(0, len(references), batch_size):
        yield build_training_batch(
            sampler,
            references[start : start + batch_size],
            feature_rows,
            labels,
            architecture,
            batch_size=batch_size,
            hops=hops,
        )


def build_validation_batch(
    sampler: TemporalNeighborSampler,
    replay: TemporalValidationReplay,
    seeds: Sequence[ValidationSeed],
    feature_rows: torch.Tensor,
    architecture: GraphArchitecture,
    *,
    batch_size: int,
    hops: int = 2,
) -> SeedBatch:
    """Score one tied offset with frozen vocabularies; caller commits only afterward."""
    if batch_size <= 0 or not seeds or len(seeds) > batch_size:
        raise HGNNContractError("Invalid tied validation batch size")
    samples = sampler.sample_validation_batch(replay, tuple(seeds), hops=hops)
    return _assemble_batch(samples, feature_rows, architecture, None)
