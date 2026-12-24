"""Synthetic Phase 6C edge and PyG integrity checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
from torch_geometric.data import HeteroData

from fraud_detection.features.availability import AvailabilityError
from fraud_detection.graph.architecture import (
    EntitySource,
    load_graph_architecture,
    require_prior_graph_context,
)
from fraud_detection.graph.assembly import GraphTopology, validate_heterodata
from fraud_detection.graph.edges import (
    EdgeConstructionError,
    build_forward_edges,
    reverse_edges,
    validate_forward_edges,
)
from fraud_detection.graph.nodes import EntityVocabulary


def test_forward_reverse_missing_and_determinism() -> None:
    entity = EntitySource("card1", "card1", "integer")
    vocabulary = EntityVocabulary(entity, {"i:1": 0, "i:2": 1})
    values = pl.Series([2.0, None, 1.0, 2.0])
    forward = build_forward_edges(values, vocabulary)
    assert forward.dtype == np.int64
    assert forward.shape == (2, 3)
    assert forward.tolist() == [[0, 2, 3], [1, 0, 1]]
    assert np.array_equal(forward, build_forward_edges(values, vocabulary))
    reverse = reverse_edges(forward)
    assert reverse.tolist() == [[1, 0, 1], [0, 2, 3]]
    validate_forward_edges(forward, 4, 2)
    assert build_forward_edges(pl.Series([None]), vocabulary).shape == (2, 0)


def test_invalid_edges_and_unseen_training_value() -> None:
    entity = EntitySource("device", "DeviceInfo", "string")
    vocabulary = EntityVocabulary(entity, {"s:known": 0})
    with pytest.raises(EdgeConstructionError, match="absent"):
        build_forward_edges(pl.Series(["new"]), vocabulary)
    for invalid in (
        np.array([[0, 0], [0, 0]], dtype=np.int64),
        np.array([[2], [0]], dtype=np.int64),
        np.array([[0], [1]], dtype=np.int64),
        np.array([[0], [0]], dtype=np.int32),
    ):
        with pytest.raises(EdgeConstructionError):
            validate_forward_edges(invalid, 2, 1)


def _synthetic_graph(root: Path) -> tuple[HeteroData, GraphTopology]:
    architecture = load_graph_architecture(root)
    times = torch.tensor([1, 1, 2], dtype=torch.long)
    entity_indices = {
        entity.node_type: torch.arange(
            1 if entity.node_type == "card1" else 0, dtype=torch.long
        )
        for entity in architecture.entities
    }
    edge_indices = {}
    edge_times = {}
    for entity in architecture.entities:
        name = entity.node_type
        forward_type = ("txn", f"has_{name}", name)
        reverse_type = (name, f"rev_has_{name}", "txn")
        forward = (
            torch.tensor([[0, 2], [0, 0]], dtype=torch.long)
            if name == "card1"
            else torch.empty((2, 0), dtype=torch.long)
        )
        edge_indices[forward_type] = forward
        edge_indices[reverse_type] = forward.flip(0)
        edge_times[forward_type] = times[forward[0]]
        edge_times[reverse_type] = edge_times[forward_type]
    topology = GraphTopology(
        torch.tensor([10, 11, 12], dtype=torch.long),
        times,
        torch.tensor([0, 1, 0], dtype=torch.long),
        entity_indices,
        edge_indices,
        edge_times,
    )
    graph = HeteroData()
    graph["txn"].num_nodes = 3
    graph["txn"].x = torch.zeros((3, 6), dtype=torch.float32)
    graph["txn"].transaction_id = topology.transaction_id
    graph["txn"].transaction_dt = times
    for name, indices in entity_indices.items():
        graph[name].num_nodes = indices.numel()
        graph[name].node_index = indices
    for key, indices in edge_indices.items():
        graph[key].edge_index = indices
        graph[key].edge_time = edge_times[key]
    graph.graph_scope = "full_training_structure_only"
    graph.temporal_rule = "strictly_earlier_per_seed_at_every_hop"
    return graph, topology


def test_heterodata_schema_reverse_time_and_label_guards() -> None:
    root = Path(__file__).resolve().parents[1]
    architecture = load_graph_architecture(root)
    graph, topology = _synthetic_graph(root)
    validate_heterodata(graph, architecture, topology, 6)
    assert len(graph.node_types) == 15
    assert len(graph.edge_types) == 28
    assert "y" not in graph["txn"]
    card_reverse = ("card1", "rev_has_card1", "txn")
    graph[card_reverse].edge_index[0, 0] = 1
    with pytest.raises(EdgeConstructionError, match="reverse"):
        validate_heterodata(graph, architecture, topology, 6)


def test_heterodata_rejects_label_and_incorrect_time() -> None:
    root = Path(__file__).resolve().parents[1]
    architecture = load_graph_architecture(root)
    graph, topology = _synthetic_graph(root)
    graph["txn"].y = topology.labels
    with pytest.raises(EdgeConstructionError, match="label"):
        validate_heterodata(graph, architecture, topology, 6)
    del graph["txn"].y
    graph[("txn", "has_card1", "card1")].edge_time = torch.tensor([2, 2])
    with pytest.raises(EdgeConstructionError, match="time"):
        validate_heterodata(graph, architecture, topology, 6)


def test_shared_entity_does_not_make_future_context_eligible() -> None:
    root = Path(__file__).resolve().parents[1]
    graph, _ = _synthetic_graph(root)
    edge_time = graph[("txn", "has_card1", "card1")].edge_time.tolist()
    assert edge_time == [1, 2]
    require_prior_graph_context(2, [edge_time[0]])
    with pytest.raises(AvailabilityError, match="strictly earlier"):
        require_prior_graph_context(1, [edge_time[1]])
