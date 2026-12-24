"""Train-only transaction indices and independent, frozen entity vocabularies."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

import numpy as np
import polars as pl

from fraud_detection.errors import DataValidationError
from fraud_detection.graph.architecture import EntitySource, normalize_entity


class NodeConstructionError(DataValidationError):
    """Raised when node inputs violate an indexing or alignment contract."""


LookupState = Literal["known", "missing", "unseen"]


@dataclass(frozen=True)
class EntityLookup:
    """A frozen lookup result that retains an unseen token for diagnostics."""

    state: LookupState
    node_index: int | None
    normalized_token: str | None


@dataclass(frozen=True)
class EntityVocabulary:
    """An immutable type-specific token-to-index mapping fitted on training rows."""

    entity: EntitySource
    indices: Mapping[str, int]

    def __post_init__(self) -> None:
        object.__setattr__(self, "indices", MappingProxyType(dict(self.indices)))

    def lookup(self, value: object) -> EntityLookup:
        """Keep absent and unseen values distinct without inventing graph nodes."""
        token = normalize_entity(value, self.entity)
        if token is None:
            return EntityLookup("missing", None, None)
        index = self.indices.get(token)
        return (
            EntityLookup("known", index, token)
            if index is not None
            else EntityLookup("unseen", None, token)
        )

    def to_frame(self) -> pl.DataFrame:
        """Serialize indices in their deterministic order."""
        return pl.DataFrame(
            {
                "node_index": pl.Series(range(len(self.indices)), dtype=pl.UInt32),
                "normalized_token": list(self.indices),
            }
        )


def index_transactions(frame: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Assign zero-based indices to a strictly ordered training population."""
    required = {"TransactionID", "TransactionDT", "isFraud"}
    if not required <= set(frame.columns):
        raise NodeConstructionError(
            f"Training rows lack {sorted(required - set(frame.columns))}"
        )
    if (
        frame.is_empty()
        or frame.select(sorted(required)).null_count().sum_horizontal().sum() != 0
    ):
        raise NodeConstructionError("Transaction ID, time and labels must be present")
    if frame["TransactionID"].n_unique() != frame.height:
        raise NodeConstructionError("TransactionID must be unique")
    if set(frame["isFraud"].unique().to_list()) - {0, 1}:
        raise NodeConstructionError("Fraud labels must be binary")
    times = frame["TransactionDT"].to_numpy()
    ids = frame["TransactionID"].to_numpy()
    if not np.array_equal(np.lexsort((ids, times)), np.arange(frame.height)):
        raise NodeConstructionError("Training rows must be ordered by time and ID")
    indexed = frame.select("TransactionID", "TransactionDT").with_row_index(
        "node_index"
    )
    labels = frame.select("isFraud").with_row_index("node_index")
    return indexed, labels


def fit_entity_vocabulary(
    values: pl.Series, entity: EntitySource
) -> tuple[EntityVocabulary, int]:
    """Normalize one training column at a time to bound materialization."""
    tokens: set[str] = set()
    missing = 0
    for value in values:
        token = normalize_entity(value, entity)
        if token is None:
            missing += 1
        else:
            tokens.add(token)
    return EntityVocabulary(
        entity, {token: i for i, token in enumerate(sorted(tokens))}
    ), missing


def validate_feature_alignment(
    transactions: pl.DataFrame,
    alignment_ids: pl.Series,
    matrix: pl.DataFrame,
    expected_names: tuple[str, ...],
) -> None:
    """Check that feature row i belongs to transaction node i."""
    if (
        not transactions["TransactionID"].equals(alignment_ids)
        or matrix.height != transactions.height
        or matrix.columns != list(expected_names)
        or any(dtype != pl.Float64 for dtype in matrix.dtypes)
        or {"TransactionID", "TransactionDT", "isFraud"} & set(matrix.columns)
    ):
        raise NodeConstructionError(
            "Graph matrix alignment, dimensions or feature order changed"
        )
