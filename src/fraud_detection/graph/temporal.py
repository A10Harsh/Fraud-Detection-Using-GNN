"""Seed-specific temporal graph neighborhoods over immutable training adjacency."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from fraud_detection.errors import DataValidationError
from fraud_detection.graph.architecture import EdgeType, load_graph_architecture
from fraud_detection.graph.edge_pipeline import verify_edge_artifacts
from fraud_detection.graph.edges import validate_forward_edges
from fraud_detection.graph.node_pipeline import verify_node_artifacts
from fraud_detection.graph.nodes import EntityVocabulary


class TemporalGraphError(DataValidationError):
    """Raised when temporal graph inputs or neighborhood cutoffs are invalid."""


@dataclass(frozen=True)
class EntityAdjacency:
    """CSR entity→transaction lists ordered by raw offset within each entity."""

    indptr: np.ndarray
    transactions: np.ndarray
    offsets: np.ndarray

    def eligible_range(self, entity_index: int, seed_offset: int) -> tuple[int, int]:
        """Return CSR positions before a raw seed offset without copying rows."""
        if entity_index < 0 or entity_index + 1 >= self.indptr.size:
            raise TemporalGraphError("Entity index is outside its typed vocabulary")
        start, end = self.indptr[entity_index : entity_index + 2]
        stop = start + np.searchsorted(
            self.offsets[start:end], seed_offset, side="left"
        )
        return int(start), int(stop)

    def prior(self, entity_index: int, seed_offset: int) -> np.ndarray:
        """Return only transaction references with offset strictly below the seed."""
        start, stop = self.eligible_range(entity_index, seed_offset)
        return self.transactions[start:stop]

    def total_degree(self, entity_index: int) -> int:
        """Count static training neighbors, including same-time and future rows."""
        return int(self.indptr[entity_index + 1] - self.indptr[entity_index])


@dataclass(frozen=True)
class TemporalNeighborhood:
    """One independent local graph with seed at transaction position zero."""

    seed_reference: int
    seed_offset: int
    transaction_references: np.ndarray
    transaction_offsets: np.ndarray
    entity_indices: dict[str, np.ndarray]
    edge_indices: dict[EdgeType, np.ndarray]
    candidate_walks: int

    @property
    def historical_transactions(self) -> int:
        return int(self.transaction_references.size - 1)

    def validate(self) -> None:
        """Check local PyG-ready edges and the seed-specific time cutoff."""
        if (
            self.transaction_references.ndim != 1
            or self.transaction_references.size == 0
            or self.transaction_references[0] != self.seed_reference
            or self.transaction_offsets.shape != self.transaction_references.shape
            or self.transaction_offsets[0] != self.seed_offset
            or np.any(self.transaction_offsets[1:] >= self.seed_offset)
            or np.unique(self.transaction_references).size
            != self.transaction_references.size
        ):
            raise TemporalGraphError(
                "Neighborhood contains a tied, future or duplicate transaction"
            )
        for name, entities in self.entity_indices.items():
            forward_type = ("txn", f"has_{name}", name)
            reverse_type = (name, f"rev_has_{name}", "txn")
            forward = self.edge_indices[forward_type]
            reverse = self.edge_indices[reverse_type]
            if (
                forward.dtype != np.int64
                or forward.shape[0] != 2
                or reverse.dtype != np.int64
                or not np.array_equal(reverse, forward[[1, 0]])
                or (forward.size and (forward.min() < 0))
                or (
                    forward.size
                    and forward[0].max() >= self.transaction_references.size
                )
                or (forward.size and forward[1].max() >= entities.size)
            ):
                raise TemporalGraphError(
                    f"{name}: local forward/reverse edge contract changed"
                )


class TemporalGraphIndex:
    """Training graph indexed once for on-demand, seed-specific lookups."""

    def __init__(
        self,
        offsets: np.ndarray,
        forward_edges: Mapping[str, np.ndarray],
        entity_counts: Mapping[str, int],
        vocabularies: Mapping[str, EntityVocabulary] | None = None,
    ) -> None:
        if (
            offsets.ndim != 1
            or offsets.dtype != np.int64
            or offsets.size == 0
            or np.any(offsets[1:] < offsets[:-1])
            or set(forward_edges) != set(entity_counts)
        ):
            raise TemporalGraphError("Training offsets or typed relation keys changed")
        self.offsets = offsets.copy()
        self.entity_counts = dict(entity_counts)
        self.vocabularies = dict(vocabularies or {})
        self.associations: dict[str, np.ndarray] = {}
        self.adjacency: dict[str, EntityAdjacency] = {}
        for name, count in self.entity_counts.items():
            forward = forward_edges[name]
            validate_forward_edges(forward, offsets.size, count)
            association = np.full(offsets.size, -1, dtype=np.int32)
            association[forward[0]] = forward[1]
            entity_sizes = np.bincount(forward[1], minlength=count)
            indptr = np.empty(count + 1, dtype=np.int64)
            indptr[0] = 0
            np.cumsum(entity_sizes, out=indptr[1:])
            # Stable grouping preserves the Phase 6B chronological transaction order.
            order = np.argsort(forward[1], kind="stable")
            transactions = forward[0][order].astype(np.int32)
            times = self.offsets[transactions]
            self.associations[name] = association
            self.adjacency[name] = EntityAdjacency(indptr, transactions, times)

    @property
    def training_count(self) -> int:
        return int(self.offsets.size)

    def training_associations(self, reference: int) -> dict[str, int]:
        """Return present typed links for one training transaction index."""
        if reference < 0 or reference >= self.training_count:
            raise TemporalGraphError("Training seed index is out of bounds")
        return {
            name: int(indices[reference])
            for name, indices in self.associations.items()
            if indices[reference] >= 0
        }

    def prior_training(self, name: str, entity_index: int, offset: int) -> np.ndarray:
        return self.adjacency[name].prior(entity_index, offset)

    def two_hop_counts(
        self,
        seed_offset: int,
        seed_associations: Mapping[str, int],
        validation_prior: Callable[[str, int, int], np.ndarray] | None = None,
    ) -> dict[str, int]:
        """Count eligible neighbors on demand, without all-pairs materialization."""
        candidates: list[np.ndarray] = []
        static_candidates = 0
        eligible_walks = 0
        for name, entity_index in seed_associations.items():
            if name not in self.adjacency:
                raise TemporalGraphError(f"Unknown entity relation: {name}")
            static_candidates += self.adjacency[name].total_degree(entity_index)
            train = self.prior_training(name, entity_index, seed_offset)
            candidates.append(train)
            eligible_walks += train.size
            if validation_prior is not None:
                prior = validation_prior(name, entity_index, seed_offset)
                candidates.append(prior)
                eligible_walks += prior.size
        unique = np.unique(np.concatenate(candidates)).size if candidates else 0
        return {
            "static_training_candidates": static_candidates,
            "eligible_candidate_walks": eligible_walks,
            "eligible_unique_transactions": int(unique),
            "known_seed_associations": len(seed_associations),
        }

    def retrieve_training(
        self, reference: int, *, hops: int = 2
    ) -> TemporalNeighborhood:
        """Build one isolated training-seed graph; 2 or more even hops are allowed."""
        associations = self.training_associations(reference)
        return self._retrieve(
            reference, int(self.offsets[reference]), associations, hops=hops
        )

    def _retrieve(
        self,
        seed_reference: int,
        seed_offset: int,
        seed_associations: Mapping[str, int],
        *,
        hops: int,
        validation_associations: Mapping[int, Mapping[str, int]] | None = None,
        validation_offsets: Mapping[int, int] | None = None,
        validation_prior: Callable[[str, int, int], np.ndarray] | None = None,
    ) -> TemporalNeighborhood:
        if hops < 2 or hops % 2:
            raise TemporalGraphError("Neighborhood hops must be an even integer >= 2")
        validation_associations = validation_associations or {}
        validation_offsets = validation_offsets or {}
        visited = {seed_reference}
        expanded_entities: set[tuple[str, int]] = set()
        frontier = {seed_reference}
        candidate_walks = 0

        def associations_for(reference: int) -> Mapping[str, int]:
            if reference == seed_reference:
                return seed_associations
            if reference < self.training_count:
                return self.training_associations(reference)
            return validation_associations[reference]

        for _ in range(hops // 2):
            next_frontier: set[int] = set()
            for reference in sorted(frontier):
                for name, entity_index in associations_for(reference).items():
                    key = (name, entity_index)
                    if key in expanded_entities:
                        continue
                    expanded_entities.add(key)
                    prior = self.prior_training(name, entity_index, seed_offset)
                    candidate_walks += prior.size
                    next_frontier.update(int(item) for item in prior)
                    if validation_prior is not None:
                        extra = validation_prior(name, entity_index, seed_offset)
                        candidate_walks += extra.size
                        next_frontier.update(int(item) for item in extra)
            next_frontier -= visited
            visited.update(next_frontier)
            frontier = next_frontier
            if not frontier:
                break
        history = sorted(visited - {seed_reference})
        references = np.array([seed_reference, *history], dtype=np.int64)
        times = np.array(
            [
                seed_offset,
                *(
                    int(self.offsets[ref])
                    if ref < self.training_count
                    else validation_offsets[ref]
                    for ref in history
                ),
            ],
            dtype=np.int64,
        )
        if np.any(times[1:] >= seed_offset):
            raise TemporalGraphError(
                "Temporal traversal reached tied or future context"
            )
        return self._materialize(
            seed_reference,
            seed_offset,
            references,
            times,
            associations_for,
            candidate_walks,
        )

    def _materialize(
        self,
        seed_reference: int,
        seed_offset: int,
        references: np.ndarray,
        times: np.ndarray,
        associations_for: Callable[[int], Mapping[str, int]],
        candidate_walks: int,
    ) -> TemporalNeighborhood:
        # Local indices let PyG batch seed views as disjoint graphs.
        links: dict[str, list[tuple[int, int]]] = {
            name: [] for name in self.entity_counts
        }
        for local_txn, reference in enumerate(references):
            for name, entity_index in associations_for(int(reference)).items():
                links[name].append((local_txn, entity_index))
        entities: dict[str, np.ndarray] = {}
        edges: dict[EdgeType, np.ndarray] = {}
        for name, pairs in links.items():
            entity_ids = np.array(
                sorted({entity for _, entity in pairs}), dtype=np.int64
            )
            entities[name] = entity_ids
            forward = np.array(
                [
                    [txn for txn, _ in pairs],
                    [int(np.searchsorted(entity_ids, entity)) for _, entity in pairs],
                ],
                dtype=np.int64,
            )
            edges[("txn", f"has_{name}", name)] = forward
            edges[(name, f"rev_has_{name}", "txn")] = forward[[1, 0]].copy()
        result = TemporalNeighborhood(
            seed_reference,
            seed_offset,
            references,
            times,
            entities,
            edges,
            candidate_walks,
        )
        result.validate()
        return result


def load_training_temporal_index(root: Path) -> TemporalGraphIndex:
    """Build the CSR time index from existing, verified Phase 6B/6C artifacts."""
    architecture = load_graph_architecture(root)
    node_manifest = verify_node_artifacts(
        root, root / "artifacts/graph/nodes/manifest.json"
    )
    edge_manifest = verify_edge_artifacts(
        root, root / "artifacts/graph/edges/manifest.json"
    )
    offsets = np.load(
        root / edge_manifest["files"]["transaction_offsets"]["path"], allow_pickle=False
    )
    counts = {
        name: item["nodes"] for name, item in node_manifest["entity_counts"].items()
    }
    forward = {
        name: np.load(root / edge_manifest["files"][name]["path"], mmap_mode="r")
        for name in counts
    }
    vocabularies: dict[str, EntityVocabulary] = {}
    for entity in architecture.entities:
        frame = pl.read_parquet(root / node_manifest["files"][entity.node_type]["path"])
        vocabularies[entity.node_type] = EntityVocabulary(
            entity,
            dict(zip(frame["normalized_token"], frame["node_index"], strict=True)),
        )
    return TemporalGraphIndex(offsets, forward, counts, vocabularies)
