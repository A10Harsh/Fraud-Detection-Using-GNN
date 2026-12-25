"""Synthetic Phase 7B HGNN tensor, gradient and leakage-boundary checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from torch_geometric.nn import HeteroConv, SAGEConv

from fraud_detection.graph.architecture import (
    GraphArchitecture,
    load_graph_architecture,
)
from fraud_detection.graph.sampling import SamplingProfile, TemporalNeighborSampler
from fraud_detection.graph.temporal import TemporalGraphIndex
from fraud_detection.models.hgnn import (
    HGNN,
    HGNNContractError,
    build_seed_graph,
    load_hgnn_config,
    validate_hgnn_config,
)

ROOT = Path(__file__).resolve().parents[1]


def _synthetic(
    feature_dim: int = 6, *, isolated: bool = False
) -> tuple[GraphArchitecture, dict[str, int], torch.Tensor, object]:
    architecture = load_graph_architecture(ROOT)
    counts = {
        entity.node_type: (
            3
            if entity.node_type == "card1"
            else 1
            if entity.node_type == "device"
            else 0
        )
        for entity in architecture.entities
    }
    edges = {
        entity.node_type: (
            np.array([[0, 2], [2, 2]], dtype=np.int64)
            if entity.node_type == "card1" and not isolated
            else np.array([[1, 2], [0, 0]], dtype=np.int64)
            if entity.node_type == "device" and not isolated
            else np.empty((2, 0), dtype=np.int64)
        )
        for entity in architecture.entities
    }
    offsets = np.array([1, 2, 3], dtype=np.int64)
    index = TemporalGraphIndex(offsets, edges, counts)
    profile = SamplingProfile("synthetic", {name: 2 for name in counts}, 42)
    sampled = TemporalNeighborSampler(index, profile).sample_training(
        0 if isolated else 2, hops=4
    )
    features = (
        torch.arange(
            sampled.graph.transaction_references.size * feature_dim, dtype=torch.float32
        ).reshape(-1, feature_dim)
        / 10
    )
    graph = build_seed_graph(sampled.graph, features, architecture)
    return architecture, counts, features, graph


def test_default_architecture_contains_all_typed_relations_and_parameters() -> None:
    architecture, counts, _, _ = _synthetic()
    config = load_hgnn_config(ROOT)
    model = HGNN(architecture, counts, 6, config)
    assert config.hidden_dim == 64 and config.layers == 2 and config.dropout == 0.2
    assert len(model.entity_embeddings) == 14
    assert len(model.convolutions) == 2
    assert all(
        isinstance(layer, HeteroConv) and layer.aggr == "mean"
        for layer in model.convolutions
    )
    assert all(len(layer.convs) == 28 for layer in model.convolutions)
    assert all(
        isinstance(conv, SAGEConv) and conv.aggr == "mean"
        for layer in model.convolutions
        for conv in layer.convs.values()
    )
    assert (
        model.entity_embeddings["card1"].weight
        is not model.entity_embeddings["device"].weight
    )


@pytest.mark.parametrize("dimension", [6, 10])
def test_forward_backward_shapes_finite_gradients_and_global_embedding_rows(
    dimension: int,
) -> None:
    architecture, counts, _, graph = _synthetic(dimension)
    model = HGNN(architecture, counts, dimension, load_hgnn_config(ROOT))
    result = model(graph, torch.tensor([0, 1], dtype=torch.long))
    assert result.logits.shape == (2,)
    assert result.transaction_embeddings.shape == (graph["txn"].num_nodes, 64)
    assert torch.isfinite(result.logits).all()
    assert torch.isfinite(result.transaction_embeddings).all()
    result.logits.sum().backward()
    assert model.transaction_projection.weight.grad is not None
    assert model.transaction_projection.weight.grad.abs().sum() > 0
    assert model.classifier.weight.grad is not None
    assert model.classifier.weight.grad.abs().sum() > 0
    card_gradient = model.entity_embeddings["card1"].weight.grad
    assert card_gradient is not None and card_gradient[2].abs().sum() > 0
    assert torch.count_nonzero(card_gradient[:2]) == 0
    assert any(
        parameter.grad is not None and parameter.grad.abs().sum() > 0
        for layer in model.convolutions
        for parameter in layer.parameters()
    )


def test_empty_relations_and_isolated_seed_keep_finite_root_representation() -> None:
    architecture, counts, _, graph = _synthetic(isolated=True)
    model = HGNN(architecture, counts, 6, load_hgnn_config(ROOT))
    model.eval()
    result = model(graph)
    assert result.logits.shape == (1,)
    assert result.transaction_embeddings.shape == (1, 64)
    assert torch.isfinite(result.logits).all()
    assert all(edges.shape == (2, 0) for edges in graph.edge_index_dict.values())


def test_eval_mode_is_deterministic_and_metadata_cannot_be_inputs() -> None:
    architecture, counts, _, graph = _synthetic()
    model = HGNN(architecture, counts, 6, load_hgnn_config(ROOT))
    model.eval()
    first = model(graph)
    second = model(graph)
    assert torch.equal(first.logits, second.logits)
    assert torch.equal(first.transaction_embeddings, second.transaction_embeddings)
    for field in ("transaction_id", "transaction_dt", "isFraud", "y"):
        graph["txn"][field] = torch.tensor([1, 3])
        with pytest.raises(HGNNContractError, match="only finite features"):
            model(graph)
        del graph["txn"][field]
    graph.graph_scope = "full_training_structure_only"
    with pytest.raises(HGNNContractError, match="seed-local"):
        model(graph)


def test_reverse_edge_and_global_index_guards() -> None:
    architecture, counts, _, graph = _synthetic()
    model = HGNN(architecture, counts, 6, load_hgnn_config(ROOT))
    reverse = ("card1", "rev_has_card1", "txn")
    graph[reverse].edge_index[0, 0] = 1
    with pytest.raises(HGNNContractError, match="reverse"):
        model(graph)
    graph[reverse].edge_index[0, 0] = 0
    graph["card1"].node_index[0] = 3
    with pytest.raises(HGNNContractError, match="global entity"):
        model(graph)


def test_config_validation_and_feature_width_guards() -> None:
    architecture, counts, features, graph = _synthetic()
    raw = {
        "version": 1,
        "status": "experimental_untrained",
        "hidden_dim": 64,
        "layers": 2,
        "neighbor_aggregation": "mean",
        "relation_aggregation": "mean",
        "activation": "elu",
        "normalization": "layernorm",
        "residual": True,
        "dropout": 0.2,
    }
    assert validate_hgnn_config(raw).hidden_dim == 64
    raw["relation_aggregation"] = "max"
    with pytest.raises(HGNNContractError, match="aggregation"):
        validate_hgnn_config(raw)
    with pytest.raises(HGNNContractError, match="six or ten"):
        HGNN(architecture, counts, 8, load_hgnn_config(ROOT))
    with pytest.raises(HGNNContractError, match="features"):
        build_seed_graph(
            TemporalNeighborSampler(
                TemporalGraphIndex(
                    np.array([1], dtype=np.int64),
                    {name: np.empty((2, 0), dtype=np.int64) for name in counts},
                    counts,
                ),
                SamplingProfile("single", {name: 1 for name in counts}, 42),
            )
            .sample_training(0)
            .graph,
            features[:, :5],
            architecture,
        )
    with pytest.raises(HGNNContractError, match="Seed indices"):
        HGNN(architecture, counts, 6, load_hgnn_config(ROOT))(
            graph, torch.tensor([100], dtype=torch.long)
        )
