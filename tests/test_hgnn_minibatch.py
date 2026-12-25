"""Seed isolation, alignment and model-level temporal leakage checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from fraud_detection.graph.architecture import load_graph_architecture
from fraud_detection.graph.nodes import EntityVocabulary
from fraud_detection.graph.sampling import SamplingProfile, TemporalNeighborSampler
from fraud_detection.graph.temporal import TemporalGraphIndex
from fraud_detection.graph.temporal_replay import TemporalValidationReplay
from fraud_detection.models.hgnn import HGNN, HGNNContractError, load_hgnn_config
from fraud_detection.models.minibatch import (
    build_training_batch,
    build_validation_batch,
    iter_training_batches,
)

ROOT = Path(__file__).resolve().parents[1]
ARCHITECTURE = load_graph_architecture(ROOT)


def _fixture(
    width: int = 6, *, future_value: float = 9.0
) -> tuple[TemporalNeighborSampler, torch.Tensor, torch.Tensor, dict[str, int]]:
    counts = {
        entity.node_type: (1 if entity.node_type == "card1" else 0)
        for entity in ARCHITECTURE.entities
    }
    edges = {name: np.empty((2, 0), dtype=np.int64) for name in counts}
    edges["card1"] = np.array([[0, 1, 2, 3, 4, 5], [0] * 6], dtype=np.int64)
    vocabularies = {
        entity.node_type: EntityVocabulary(
            entity, {"i:1": 0} if entity.node_type == "card1" else {}
        )
        for entity in ARCHITECTURE.entities
    }
    index = TemporalGraphIndex(
        np.array([1, 2, 2, 3, 4, 5], dtype=np.int64),
        edges,
        counts,
        vocabularies,
    )
    sampler = TemporalNeighborSampler(
        index, SamplingProfile("test", {name: 3 for name in counts}, 42)
    )
    features = torch.arange(6 * width, dtype=torch.float32).reshape(6, width) / 10
    features[-1] = future_value
    labels = torch.tensor([1, 0, 1, 0, 1, 0], dtype=torch.long)
    return sampler, features, labels, counts


@pytest.mark.parametrize("width", [6, 10])
def test_batch_alignment_isolation_and_finite_gradients(width: int) -> None:
    sampler, features, labels, counts = _fixture(width)
    batch = build_training_batch(
        sampler, [3, 4], features, labels, ARCHITECTURE, batch_size=2, hops=4
    )
    assert batch.seed_references == (3, 4)
    assert batch.labels.tolist() == [0, 1]
    assert batch.seed_indices.tolist() == batch.graph["txn"].ptr[:-1].tolist()
    assert "y" not in batch.graph["txn"]
    assert "isFraud" not in batch.graph["txn"]
    assert batch.graph["txn"].x[batch.seed_indices].equal(features[[3, 4]])
    card = batch.graph["card1"]
    assert card.node_index.tolist() == [0, 0]
    assert card.batch.tolist() == [0, 1]
    forward = batch.graph[("txn", "has_card1", "card1")].edge_index
    assert torch.equal(batch.graph["txn"].batch[forward[0]], card.batch[forward[1]])
    torch.manual_seed(17)
    model = HGNN(ARCHITECTURE, counts, width, load_hgnn_config(ROOT))
    result = model(batch.graph, batch.seed_indices)
    assert result.logits.shape == (2,) and torch.isfinite(result.logits).all()
    result.logits.sum().backward()
    assert model.transaction_projection.weight.grad.abs().sum() > 0
    assert model.entity_embeddings["card1"].weight.grad.abs().sum() > 0


def test_cross_component_edge_is_rejected_even_for_same_global_entity() -> None:
    sampler, features, labels, counts = _fixture()
    batch = build_training_batch(
        sampler, [3, 4], features, labels, ARCHITECTURE, batch_size=2
    )
    edge = batch.graph[("txn", "has_card1", "card1")].edge_index
    reverse = batch.graph[("card1", "rev_has_card1", "txn")].edge_index
    edge[1, 0] = 1
    reverse[0, 0] = 1
    model = HGNN(ARCHITECTURE, counts, 6, load_hgnn_config(ROOT))
    with pytest.raises(HGNNContractError, match="cross-seed"):
        model(batch.graph, batch.seed_indices)


def test_single_batch_reorder_and_future_change_prediction_invariance() -> None:
    sampler, features, labels, counts = _fixture()
    torch.manual_seed(13)
    model = HGNN(ARCHITECTURE, counts, 6, load_hgnn_config(ROOT)).eval()

    def logits(order: list[int], rows: torch.Tensor = features) -> dict[int, float]:
        batch = build_training_batch(
            sampler, order, rows, labels, ARCHITECTURE, batch_size=len(order), hops=4
        )
        with torch.inference_mode():
            values = model(batch.graph, batch.seed_indices).logits.tolist()
        return dict(zip(order, values, strict=True))

    single = logits([3])[3]
    for order in ([3, 1, 4], [4, 3, 2], [2, 4, 3]):
        assert logits(order)[3] == pytest.approx(single, rel=1e-5, abs=1e-6)
    changed = features.clone()
    changed[4:] = 999
    assert logits([3, 4], changed)[3] == pytest.approx(single, rel=1e-5, abs=1e-6)
    tied = logits([1])[1]
    assert logits([1, 2])[1] == pytest.approx(tied, rel=1e-5, abs=1e-6)
    assert logits([2, 1])[1] == pytest.approx(tied, rel=1e-5, abs=1e-6)
    extended_edges = {
        name: np.empty((2, 0), dtype=np.int64) for name in sampler.index.entity_counts
    }
    extended_edges["card1"] = np.array([[0, 1, 2, 3, 4, 5, 6], [0] * 7], dtype=np.int64)
    future_index = TemporalGraphIndex(
        np.array([1, 2, 2, 3, 4, 5, 6], dtype=np.int64),
        extended_edges,
        counts,
    )
    future_sampler = TemporalNeighborSampler(future_index, sampler.profile)
    future_rows = torch.cat((features, torch.full((1, 6), 123.0)), dim=0)
    future_labels = torch.cat((labels, torch.tensor([1])), dim=0)
    future_batch = build_training_batch(
        future_sampler,
        [3],
        future_rows,
        future_labels,
        ARCHITECTURE,
        batch_size=1,
        hops=4,
    )
    with torch.inference_mode():
        future_logit = model(future_batch.graph, future_batch.seed_indices).logits[0]
    assert future_logit.item() == pytest.approx(single, rel=1e-5, abs=1e-6)
    assert all(
        offset < 3
        for offset in sampler.sample_training(3, hops=4).graph.transaction_offsets[1:]
    )


def test_relation_absent_in_one_component_does_not_change_its_logit() -> None:
    counts = {
        entity.node_type: (1 if entity.node_type in {"card1", "device"} else 0)
        for entity in ARCHITECTURE.entities
    }
    edges = {name: np.empty((2, 0), dtype=np.int64) for name in counts}
    edges["card1"] = np.array([[0, 2], [0, 0]], dtype=np.int64)
    edges["device"] = np.array([[1, 3], [0, 0]], dtype=np.int64)
    index = TemporalGraphIndex(np.array([1, 2, 3, 4]), edges, counts)
    sampler = TemporalNeighborSampler(
        index, SamplingProfile("mixed", {name: 2 for name in counts}, 42)
    )
    features = torch.arange(24, dtype=torch.float32).reshape(4, 6) / 10
    labels = torch.zeros(4, dtype=torch.long)
    single = build_training_batch(
        sampler, [2], features, labels, ARCHITECTURE, batch_size=1
    )
    mixed = build_training_batch(
        sampler, [2, 3], features, labels, ARCHITECTURE, batch_size=2
    )
    torch.manual_seed(13)
    model = HGNN(ARCHITECTURE, counts, 6, load_hgnn_config(ROOT)).eval()
    with torch.inference_mode():
        expected = model(single.graph, single.seed_indices).logits[0]
        actual = model(mixed.graph, mixed.seed_indices).logits[0]
    assert actual.item() == pytest.approx(expected.item(), rel=1e-5, abs=1e-6)


def test_empty_neighborhood_chunking_and_input_guards() -> None:
    sampler, features, labels, _ = _fixture(10)
    batches = list(
        iter_training_batches(
            sampler, [0, 3, 4], features, labels, ARCHITECTURE, batch_size=2
        )
    )
    assert [batch.seed_references for batch in batches] == [(0, 3), (4,)]
    assert batches[0].component_references[0] == (0,)
    assert batches[0].graph["txn"].x.shape[1] == 10
    with pytest.raises(HGNNContractError, match="references"):
        build_training_batch(
            sampler, [3, 3], features, labels, ARCHITECTURE, batch_size=2
        )
    with pytest.raises(HGNNContractError, match="feature count"):
        build_training_batch(
            sampler, [3], features[:-1], labels, ARCHITECTURE, batch_size=1
        )


def test_tied_validation_replay_keeps_vocab_and_features_frozen() -> None:
    sampler, training_features, _, counts = _fixture()
    replay = TemporalValidationReplay(sampler.index)
    source = {
        entity.source_column: 1 if entity.node_type == "card1" else None
        for entity in ARCHITECTURE.entities
    }
    source["addr1"] = 999  # A new validation value must remain unseen.
    seeds = (
        replay.make_seed(6, 1006, 6, source),
        replay.make_seed(7, 1007, 6, source),
    )
    original_vocabs = {
        name: dict(vocabulary.indices)
        for name, vocabulary in sampler.index.vocabularies.items()
    }
    rows = torch.cat((training_features, torch.zeros((2, 6))), dim=0)
    original_rows = rows.clone()
    batch = build_validation_batch(
        sampler, replay, seeds[::-1], rows, ARCHITECTURE, batch_size=2, hops=4
    )
    assert batch.seed_references == (6, 7)
    assert batch.labels is None
    assert all(
        ref < 6 for component in batch.component_references for ref in component[1:]
    )
    assert batch.graph["addr1"].num_nodes == 0
    model = HGNN(ARCHITECTURE, counts, 6, load_hgnn_config(ROOT)).eval()
    with torch.inference_mode():
        assert torch.isfinite(model(batch.graph, batch.seed_indices).logits).all()
    assert torch.equal(rows, original_rows)
    assert original_vocabs == {
        name: dict(vocabulary.indices)
        for name, vocabulary in sampler.index.vocabularies.items()
    }
    replay.commit_batch(seeds)
    later = replay.make_seed(8, 1008, 7, source)
    later_rows = torch.cat((rows, torch.zeros((1, 6))), dim=0)
    assert replay.prior_count("card1", 0, 7) == 2
    wide_sampler = TemporalNeighborSampler(
        sampler.index, SamplingProfile("wide", {name: 20 for name in counts}, 42)
    )
    later_batch = build_validation_batch(
        wide_sampler, replay, (later,), later_rows, ARCHITECTURE, batch_size=1
    )
    assert any(ref in (6, 7) for ref in later_batch.component_references[0][1:])
