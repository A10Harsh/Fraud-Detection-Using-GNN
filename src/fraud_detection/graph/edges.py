"""Deterministic typed transaction-entity edges for the training structure."""

from __future__ import annotations

import numpy as np
import polars as pl

from fraud_detection.errors import DataValidationError
from fraud_detection.graph.nodes import EntityVocabulary


class EdgeConstructionError(DataValidationError):
    """Raised when an association or edge tensor violates the graph contract."""


def build_forward_edges(values: pl.Series, vocabulary: EntityVocabulary) -> np.ndarray:
    """Return txn→entity indices in transaction order, shape (2, E), int64.

    A row contributes at most one edge for this relation. Missing rows contribute
    none; an unseen token means the training-fitted vocabulary is inconsistent.
    """
    transaction_indices: list[int] = []
    entity_indices: list[int] = []
    for transaction_index, value in enumerate(values):
        lookup = vocabulary.lookup(value)
        if lookup.state == "missing":
            continue
        if lookup.state != "known" or lookup.node_index is None:
            raise EdgeConstructionError(
                f"{vocabulary.entity.node_type}: training value absent from vocabulary"
            )
        transaction_indices.append(transaction_index)
        entity_indices.append(lookup.node_index)
    # Empty relations still need PyG's required 2×0 shape and long dtype.
    return np.array([transaction_indices, entity_indices], dtype=np.int64)


def reverse_edges(forward: np.ndarray) -> np.ndarray:
    """Create entity→txn edges in the exact corresponding column order."""
    if forward.ndim != 2 or forward.shape[0] != 2 or forward.dtype != np.int64:
        raise EdgeConstructionError(
            "Forward edge_index must be int64 with shape (2, E)"
        )
    return forward[[1, 0], :].copy()


def validate_forward_edges(
    forward: np.ndarray, transaction_count: int, entity_count: int
) -> None:
    """Reject duplicate, unsorted or out-of-range typed associations."""
    if forward.ndim != 2 or forward.shape[0] != 2 or forward.dtype != np.int64:
        raise EdgeConstructionError("edge_index must be int64 with shape (2, E)")
    if transaction_count < 0 or entity_count < 0:
        raise EdgeConstructionError("Node counts cannot be negative")
    if forward.shape[1] == 0:
        return
    transactions, entities = forward
    if (
        np.any(transactions < 0)
        or np.any(transactions >= transaction_count)
        or np.any(entities < 0)
        or np.any(entities >= entity_count)
        or np.any(transactions[1:] <= transactions[:-1])
    ):
        raise EdgeConstructionError(
            "Edges must be in transaction order, unique and within typed bounds"
        )
