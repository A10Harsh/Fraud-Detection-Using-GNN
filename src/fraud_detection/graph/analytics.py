"""Retrospective, training-only structural summaries of the typed graph."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from fraud_detection.errors import DataValidationError
from fraud_detection.graph.edges import validate_forward_edges


class GraphAnalyticsError(DataValidationError):
    """Raised when analytic inputs disagree with verified node or edge contracts."""


def degree_summary(degrees: np.ndarray) -> dict[str, int | float | None]:
    """Summarize nonnegative node degrees, including zero-degree nodes."""
    if degrees.ndim != 1 or np.any(degrees < 0):
        raise GraphAnalyticsError("Degrees must be a nonnegative one-dimensional array")
    if degrees.size == 0:
        return {key: None for key in ("mean", "median", "maximum", "p90", "p95", "p99")}
    percentiles = np.percentile(degrees, [50, 90, 95, 99])
    return {
        "mean": round(float(degrees.mean()), 6),
        "median": round(float(percentiles[0]), 6),
        "maximum": (
            int(degrees.max())
            if degrees.dtype.kind in "iu"
            else round(float(degrees.max()), 6)
        ),
        "p90": round(float(percentiles[1]), 6),
        "p95": round(float(percentiles[2]), 6),
        "p99": round(float(percentiles[3]), 6),
    }


def component_summary(
    transaction_count: int,
    entity_counts: Mapping[str, int],
    edges: Mapping[str, np.ndarray],
) -> dict[str, int | float]:
    """Find weak components of the undirected typed incidence structure.

    Only forward associations are needed: scipy treats them as undirected for
    this calculation, avoiding a second copy of all reverse edges.
    """
    total_nodes = transaction_count + sum(entity_counts.values())
    if transaction_count < 1 or total_nodes >= 2**31:
        raise GraphAnalyticsError("Component graph needs 1..2^31-1 nodes")
    rows: list[np.ndarray] = []
    columns: list[np.ndarray] = []
    offset = transaction_count
    for name, count in entity_counts.items():
        forward = edges[name]
        validate_forward_edges(forward, transaction_count, count)
        rows.append(forward[0].astype(np.int32, copy=False))
        columns.append((forward[1] + offset).astype(np.int32))
        offset += count
    source = np.concatenate(rows) if rows else np.empty(0, dtype=np.int32)
    target = np.concatenate(columns) if columns else np.empty(0, dtype=np.int32)
    # A single orientation suffices for weak connectivity and saves memory.
    adjacency = coo_matrix(
        (np.ones(source.size, dtype=np.int8), (source, target)),
        shape=(total_nodes, total_nodes),
    ).tocsr()
    component_count, membership = connected_components(adjacency, directed=False)
    sizes = np.bincount(membership, minlength=component_count)
    largest = int(np.argmax(sizes))
    transaction_members = int(
        np.count_nonzero(membership[:transaction_count] == largest)
    )
    return {
        "components": int(component_count),
        "largest_component_nodes": int(sizes[largest]),
        "largest_component_node_coverage": round(
            float(sizes[largest] / total_nodes), 6
        ),
        "largest_component_transactions": transaction_members,
        "largest_component_transaction_coverage": round(
            transaction_members / transaction_count, 6
        ),
    }


def relation_summary(
    forward: np.ndarray,
    transaction_count: int,
    entity_count: int,
    labels: np.ndarray,
    *,
    minimum_support: int = 200,
) -> dict[str, Any]:
    """Describe one bipartite relation and supported retrospective fraud lift."""
    if transaction_count < 1 or entity_count < 0:
        raise GraphAnalyticsError("Relation node counts must be valid")
    validate_forward_edges(forward, transaction_count, entity_count)
    if minimum_support < 1:
        raise GraphAnalyticsError("minimum_support must be positive")
    if labels.shape != (transaction_count,) or np.any((labels != 0) & (labels != 1)):
        raise GraphAnalyticsError("Relation labels must align with transaction nodes")
    entity_degrees = np.bincount(forward[1], minlength=entity_count).astype(np.int64)
    fraud_counts = np.bincount(
        forward[1][labels[forward[0]] == 1], minlength=entity_count
    ).astype(np.int64)
    total_fraud = int(labels.sum())
    baseline = total_fraud / transaction_count if total_fraud else 0.0
    supported = np.flatnonzero(entity_degrees >= minimum_support)
    supported_lift = (
        fraud_counts[supported] / entity_degrees[supported] / baseline
        if baseline > 0
        else np.zeros(supported.size, dtype=np.float64)
    )
    ranked = sorted(
        (
            int(index)
            for index, lift in zip(supported, supported_lift, strict=True)
            if lift > 1
        ),
        key=lambda index: (
            -fraud_counts[index] / entity_degrees[index] / baseline,
            -entity_degrees[index],
            index,
        ),
    )
    hub_indices = sorted(
        range(entity_count), key=lambda index: (-entity_degrees[index], index)
    )[:3]
    two_hop_walks = int(np.sum(entity_degrees * (entity_degrees - 1), dtype=np.int64))
    top_one_percent = max(1, math.ceil(entity_count * 0.01)) if entity_count else 0
    fraud_ranked = np.sort(fraud_counts)[::-1]
    degree_values, degree_frequencies = np.unique(entity_degrees, return_counts=True)
    return {
        "edges_each_direction": int(forward.shape[1]),
        "density": round(forward.shape[1] / (transaction_count * entity_count), 10)
        if entity_count
        else None,
        "entity_degree": degree_summary(entity_degrees),
        "entity_degree_histogram": {
            str(int(degree)): int(count)
            for degree, count in zip(degree_values, degree_frequencies, strict=True)
        },
        "isolated_entities": int(np.count_nonzero(entity_degrees == 0)),
        "fraud_link_count": int(fraud_counts.sum()),
        "fraud_transaction_coverage": round(fraud_counts.sum() / total_fraud, 6)
        if total_fraud
        else None,
        "supported_entities": int(supported.size),
        "supported_lift": degree_summary(supported_lift),
        "top_supported_lift": [
            {
                "entity_index": index,
                "support": int(entity_degrees[index]),
                "fraud_count": int(fraud_counts[index]),
                "fraud_prevalence": round(
                    float(fraud_counts[index] / entity_degrees[index]), 6
                ),
                "lift": round(
                    float(fraud_counts[index] / entity_degrees[index] / baseline), 6
                ),
            }
            for index in ranked[:5]
        ],
        "top_hubs": [
            {
                "entity_index": index,
                "degree": int(entity_degrees[index]),
                "relation_edge_share": round(
                    float(entity_degrees[index] / forward.shape[1]), 6
                )
                if forward.shape[1]
                else None,
            }
            for index in hub_indices
        ],
        "top_one_percent_entity_fraud_link_share": round(
            float(fraud_ranked[:top_one_percent].sum() / fraud_counts.sum()), 6
        )
        if fraud_counts.sum()
        else None,
        "two_hop_walks": two_hop_walks,
        "largest_hub_two_hop_share": round(
            float(entity_degrees.max() * (entity_degrees.max() - 1) / two_hop_walks), 6
        )
        if two_hop_walks
        else None,
    }


def analyze_training_graph(
    transaction_count: int,
    entity_counts: Mapping[str, int],
    edges: Mapping[str, np.ndarray],
    labels: np.ndarray,
    *,
    minimum_support: int = 200,
) -> dict[str, Any]:
    """Combine structural and retrospective label summaries of fixed topology."""
    if (
        labels.shape != (transaction_count,)
        or labels.dtype.kind not in "iu"
        or np.any((labels != 0) & (labels != 1))
        or set(edges) != set(entity_counts)
        or transaction_count < 1
    ):
        raise GraphAnalyticsError(
            "Training labels, node counts or relation keys changed"
        )
    transaction_degrees = np.zeros(transaction_count, dtype=np.int64)
    entity_degree_arrays: list[np.ndarray] = []
    relation_results: dict[str, Any] = {}
    for name, entity_count in entity_counts.items():
        forward = edges[name]
        validate_forward_edges(forward, transaction_count, entity_count)
        transaction_degrees[forward[0]] += 1
        entity_degree_arrays.append(np.bincount(forward[1], minlength=entity_count))
        relation_results[name] = relation_summary(
            forward,
            transaction_count,
            entity_count,
            labels,
            minimum_support=minimum_support,
        )
    fraud_mask = labels == 1
    fraud_links = sum(item["fraud_link_count"] for item in relation_results.values())
    for item in relation_results.values():
        item["fraud_link_share_across_types"] = (
            round(item["fraud_link_count"] / fraud_links, 6) if fraud_links else None
        )
    component = component_summary(transaction_count, entity_counts, edges)
    all_entity_degrees = np.concatenate(entity_degree_arrays)
    entity_degree_values, entity_degree_frequencies = np.unique(
        all_entity_degrees, return_counts=True
    )
    return {
        "transaction_nodes": transaction_count,
        "entity_nodes": sum(entity_counts.values()),
        "node_types": 1 + len(entity_counts),
        "directed_relation_types": 2 * len(entity_counts),
        "forward_edges": sum(
            item["edges_each_direction"] for item in relation_results.values()
        ),
        "directed_edges": 2
        * sum(item["edges_each_direction"] for item in relation_results.values()),
        "training_fraud_count": int(fraud_mask.sum()),
        "training_fraud_prevalence": round(float(fraud_mask.mean()), 6),
        "minimum_entity_support": minimum_support,
        "transaction_degree": degree_summary(transaction_degrees),
        "entity_degree": degree_summary(all_entity_degrees),
        "entity_degree_histogram": {
            str(int(degree)): int(count)
            for degree, count in zip(
                entity_degree_values, entity_degree_frequencies, strict=True
            )
        },
        "fraud_transaction_degree": degree_summary(transaction_degrees[fraud_mask]),
        "legitimate_transaction_degree": degree_summary(
            transaction_degrees[~fraud_mask]
        ),
        "fraud_transaction_degree_histogram": {
            str(index): int(count)
            for index, count in enumerate(np.bincount(transaction_degrees[fraud_mask]))
            if count
        },
        "legitimate_transaction_degree_histogram": {
            str(index): int(count)
            for index, count in enumerate(np.bincount(transaction_degrees[~fraud_mask]))
            if count
        },
        "transaction_degree_histogram": {
            str(index): int(count)
            for index, count in enumerate(np.bincount(transaction_degrees))
            if count
        },
        "isolated_transactions": int(np.count_nonzero(transaction_degrees == 0)),
        "isolated_entities": sum(
            item["isolated_entities"] for item in relation_results.values()
        ),
        "components": component,
        "relations": relation_results,
        "total_two_hop_walks": sum(
            item["two_hop_walks"] for item in relation_results.values()
        ),
    }
