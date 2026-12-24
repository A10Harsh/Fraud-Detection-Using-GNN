"""Synthetic structural and retrospective Phase 6D analytics tests."""

from __future__ import annotations

import json

import numpy as np
import pytest

from fraud_detection.graph.analytics import (
    GraphAnalyticsError,
    analyze_training_graph,
    component_summary,
    degree_summary,
    relation_summary,
)
from fraud_detection.graph.edges import EdgeConstructionError


def _edge_index(transactions: list[int], entities: list[int]) -> np.ndarray:
    return np.array([transactions, entities], dtype=np.int64)


def test_degree_density_components_and_fraud_comparison() -> None:
    edges = {
        "card1": _edge_index([0, 1, 2, 3], [0, 0, 0, 1]),
        "device": _edge_index([0, 1, 3], [0, 1, 0]),
    }
    labels = np.array([0, 1, 0, 1], dtype=np.int8)
    result = analyze_training_graph(
        4, {"card1": 2, "device": 2}, edges, labels, minimum_support=2
    )
    assert result["forward_edges"] == 7
    assert result["directed_edges"] == 14
    assert result["transaction_degree"]["maximum"] == 2
    assert result["fraud_transaction_degree"]["mean"] == 2.0
    assert result["legitimate_transaction_degree"]["mean"] == 1.5
    assert result["relations"]["card1"]["density"] == 0.5
    assert result["relations"]["device"]["density"] == 0.375
    assert result["total_two_hop_walks"] == 8
    assert result["components"]["components"] == 1
    assert result["components"]["largest_component_node_coverage"] == 1.0
    assert result["isolated_transactions"] == 0
    assert result["isolated_entities"] == 0
    assert json.dumps(result, sort_keys=True) == json.dumps(
        analyze_training_graph(
            4, {"card1": 2, "device": 2}, edges, labels, minimum_support=2
        ),
        sort_keys=True,
    )


def test_isolates_and_largest_component_coverage() -> None:
    result = component_summary(3, {"card1": 2}, {"card1": _edge_index([0, 1], [0, 0])})
    assert result["components"] == 3
    assert result["largest_component_nodes"] == 3
    assert result["largest_component_node_coverage"] == 0.6
    assert result["largest_component_transactions"] == 2


def test_supported_lift_and_hub_concentration() -> None:
    forward = _edge_index([0, 1, 2, 3], [0, 0, 1, 1])
    labels = np.array([1, 1, 0, 0], dtype=np.int8)
    result = relation_summary(forward, 4, 2, labels, minimum_support=2)
    assert result["supported_entities"] == 2
    assert result["top_supported_lift"] == [
        {
            "entity_index": 0,
            "support": 2,
            "fraud_count": 2,
            "fraud_prevalence": 1.0,
            "lift": 2.0,
        }
    ]
    assert result["top_one_percent_entity_fraud_link_share"] == 1.0
    assert result["top_hubs"][0]["degree"] == 2
    assert result["two_hop_walks"] == 4
    assert result["supported_lift"]["maximum"] == 2.0


def test_invalid_inputs_are_rejected() -> None:
    with pytest.raises(GraphAnalyticsError):
        degree_summary(np.array([0, -1]))
    with pytest.raises(GraphAnalyticsError):
        analyze_training_graph(2, {"card1": 1}, {}, np.array([0, 1]))
    with pytest.raises(GraphAnalyticsError):
        relation_summary(_edge_index([0], [0]), 2, 1, np.array([1]), minimum_support=1)
    with pytest.raises(GraphAnalyticsError):
        relation_summary(
            _edge_index([0], [0]), 2, 1, np.array([0, 1]), minimum_support=0
        )
    with pytest.raises(EdgeConstructionError):
        component_summary(2, {"card1": 1}, {"card1": _edge_index([0, 0], [0, 0])})
