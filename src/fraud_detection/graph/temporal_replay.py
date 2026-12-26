"""Chronological validation replay with frozen training entity vocabularies."""

from __future__ import annotations

import bisect
import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from fraud_detection.eda.access import scan_validation
from fraud_detection.graph.nodes import EntityLookup
from fraud_detection.graph.temporal import (
    TemporalGraphError,
    TemporalGraphIndex,
    TemporalNeighborhood,
)
from fraud_detection.splitting.pipeline import sha256


@dataclass(frozen=True)
class ValidationSeed:
    """One validation row with frozen known/missing/unseen typed lookups."""

    reference: int
    transaction_id: int
    offset: int
    lookups: Mapping[str, EntityLookup]

    @property
    def associations(self) -> dict[str, int]:
        return {
            name: lookup.node_index
            for name, lookup in self.lookups.items()
            if lookup.node_index is not None
        }

    @property
    def state_counts(self) -> dict[str, int]:
        return {
            state: sum(lookup.state == state for lookup in self.lookups.values())
            for state in ("known", "missing", "unseen")
        }


class TemporalValidationReplay:
    """Append validation history only after each equal-offset batch is scored."""

    def __init__(self, index: TemporalGraphIndex) -> None:
        if set(index.vocabularies) != set(index.entity_counts):
            raise TemporalGraphError(
                "Validation replay requires every train-only vocabulary"
            )
        self.index = index
        self.last_committed_offset = int(index.offsets[-1])
        self._times: dict[str, dict[int, list[int]]] = {
            name: {} for name in index.entity_counts
        }
        self._references: dict[str, dict[int, list[int]]] = {
            name: {} for name in index.entity_counts
        }
        self._committed_associations: dict[int, dict[str, int]] = {}
        self._committed_offsets: dict[int, int] = {}

    def make_seed(
        self,
        reference: int,
        transaction_id: int,
        offset: int,
        source_values: Mapping[str, object],
    ) -> ValidationSeed:
        """Normalize one validation row against frozen training vocabularies only."""
        if reference < self.index.training_count or offset <= int(
            self.index.offsets[-1]
        ):
            raise TemporalGraphError("Validation seed must follow the training cutoff")
        lookups: dict[str, EntityLookup] = {}
        for name, vocabulary in self.index.vocabularies.items():
            source = vocabulary.entity.source_column
            if source not in source_values:
                raise TemporalGraphError(f"Validation row lacks {source}")
            lookups[name] = vocabulary.lookup(source_values[source])
        return ValidationSeed(reference, transaction_id, offset, lookups)

    def _batch(self, seeds: tuple[ValidationSeed, ...]) -> tuple[ValidationSeed, ...]:
        if not seeds:
            raise TemporalGraphError("Validation batch cannot be empty")
        ordered = tuple(sorted(seeds, key=lambda item: item.transaction_id))
        offset = ordered[0].offset
        if (
            offset <= self.last_committed_offset
            or any(seed.offset != offset for seed in ordered)
            or len({seed.reference for seed in ordered}) != len(ordered)
            or len({seed.transaction_id for seed in ordered}) != len(ordered)
            or any(seed.reference in self._committed_associations for seed in ordered)
        ):
            raise TemporalGraphError(
                "Validation batch is tied, duplicate or out of order"
            )
        return ordered

    def prior(self, name: str, entity_index: int, seed_offset: int) -> np.ndarray:
        """Binary-search committed validation rows strictly before the seed."""
        references = self._references[name].get(entity_index, [])
        stop = self.prior_count(name, entity_index, seed_offset)
        return np.asarray(references[:stop], dtype=np.int64)

    def prior_count(self, name: str, entity_index: int, seed_offset: int) -> int:
        """Count eligible committed rows without materializing their references."""
        return bisect.bisect_left(self._times[name].get(entity_index, []), seed_offset)

    def take_prior_positions(
        self, name: str, entity_index: int, positions: np.ndarray
    ) -> np.ndarray:
        """Take only requested positions in a committed typed history list."""
        references = self._references[name].get(entity_index, [])
        return np.fromiter(
            (references[int(position)] for position in positions),
            dtype=np.int64,
            count=positions.size,
        )

    def diagnose_seed(self, seed: ValidationSeed) -> dict[str, int]:
        """Count structural versus eligible two-hop context before committing."""
        return {
            **self.index.two_hop_counts(seed.offset, seed.associations, self.prior),
            **{f"{name}_entities": count for name, count in seed.state_counts.items()},
        }

    def neighborhoods_for_batch(
        self, seeds: tuple[ValidationSeed, ...], *, hops: int = 2
    ) -> tuple[TemporalNeighborhood, ...]:
        """Return disjoint seed views; do not publish tied rows into history."""
        ordered = self._batch(seeds)
        return tuple(
            self.index._retrieve(
                seed.reference,
                seed.offset,
                seed.associations,
                hops=hops,
                validation_associations=self._committed_associations,
                validation_offsets=self._committed_offsets,
                validation_prior=self.prior,
            )
            for seed in ordered
        )

    def commit_batch(self, seeds: tuple[ValidationSeed, ...]) -> None:
        """Make all tied rows visible together only after their scores are produced."""
        ordered = self._batch(seeds)
        for seed in ordered:
            associations = seed.associations
            self._committed_associations[seed.reference] = associations
            self._committed_offsets[seed.reference] = seed.offset
            for name, entity_index in associations.items():
                self._times[name].setdefault(entity_index, []).append(seed.offset)
                self._references[name].setdefault(entity_index, []).append(
                    seed.reference
                )
        self.last_committed_offset = ordered[0].offset


def load_validation_rows(root: Path, index: TemporalGraphIndex) -> pl.DataFrame:
    """Read verified validation fields in canonical time and ID order."""
    path = root / "data/splits/validation.parquet"
    manifest = json.loads((root / "data/splits/split_metrics.json").read_text())
    expected = manifest["splits"]["validation"]
    if sha256(path) != expected["sha256"]:
        raise TemporalGraphError("Validation split fingerprint changed")
    columns = [
        "TransactionID",
        "TransactionDT",
        *(
            vocabulary.entity.source_column
            for vocabulary in index.vocabularies.values()
        ),
    ]
    rows = (
        scan_validation(path)
        .select(columns)
        .collect()
        .sort("TransactionDT", "TransactionID")
    )
    if (
        rows.height != expected["transaction_count"]
        or rows["TransactionID"].null_count()
        or rows["TransactionID"].n_unique() != rows.height
        or rows["TransactionDT"].null_count()
        or rows["TransactionDT"].min() <= index.offsets[-1]
    ):
        raise TemporalGraphError("Validation row count, IDs or time boundary changed")
    return rows


def validation_batches(
    rows: pl.DataFrame, replay: TemporalValidationReplay
) -> Iterator[tuple[ValidationSeed, ...]]:
    """Yield canonical equal-offset groups without loading labels or future state."""
    current_offset: int | None = None
    batch: list[ValidationSeed] = []
    # Canonical order makes validation references invariant to input row shuffles.
    for row_position, row in enumerate(
        rows.sort("TransactionDT", "TransactionID").iter_rows(named=True)
    ):
        offset = int(row["TransactionDT"])
        if batch and offset != current_offset:
            yield tuple(batch)
            batch = []
        batch.append(
            replay.make_seed(
                replay.index.training_count + row_position,
                int(row["TransactionID"]),
                offset,
                row,
            )
        )
        current_offset = offset
    if batch:
        yield tuple(batch)
