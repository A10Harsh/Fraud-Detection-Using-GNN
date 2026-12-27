"""Phase 8B synthetic attention, candidate and gradient checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from torch_geometric.data import Batch

from fraud_detection.graph.architecture import load_graph_architecture
from fraud_detection.graph.sampling import (
    SampledNeighborhood,
    SamplingProfile,
    TemporalNeighborSampler,
)
from fraud_detection.graph.temporal import TemporalGraphError, TemporalGraphIndex
from fraud_detection.models.agaep_contract import AGAEPContractError, load_agaep_config
from fraud_detection.models.agaep_generator import (
    EdgeTypeAttentionGenerator,
    GeneratorCandidates,
    build_generator_candidates,
    hgnn_entity_states,
)
from fraud_detection.models.hgnn import HGNN, build_seed_graph, load_hgnn_config

ROOT = Path(__file__).resolve().parents[1]
ARCH = load_graph_architecture(ROOT)


def _fixture(
    width: int = 6, *, isolated: bool = False, future: float = 9.0
) -> tuple[
    Batch,
    tuple[SampledNeighborhood, ...],
    GeneratorCandidates,
    HGNN,
    EdgeTypeAttentionGenerator,
    dict[str, int],
]:
    counts = {
        entity.node_type: (1 if entity.node_type in {"card1", "device"} else 0)
        for entity in ARCH.entities
    }
    edges = {name: np.empty((2, 0), dtype=np.int64) for name in counts}
    if not isolated:
        edges["card1"] = np.array([[0, 1, 2, 3, 4], [0] * 5], dtype=np.int64)
        edges["device"] = np.array([[0, 2, 3, 4], [0] * 4], dtype=np.int64)
    offsets = np.array([1, 2, 2, 3, 4], dtype=np.int64)
    index = TemporalGraphIndex(offsets, edges, counts)
    profile = SamplingProfile("fixture", {name: 5 for name in counts}, 11)
    sampler = TemporalNeighborSampler(index, profile)
    samples = sampler.sample_training_batch((3, 4), hops=2)
    features = torch.arange(5 * width, dtype=torch.float32).reshape(5, width) / 10
    features[-1] = future
    graph = Batch.from_data_list(
        [
            build_seed_graph(
                sample.graph,
                features[sample.graph.transaction_references],
                ARCH,
            )
            for sample in samples
        ]
    )
    torch.manual_seed(7)
    discriminator = HGNN(ARCH, counts, width, load_hgnn_config(ROOT)).eval()
    generator = EdgeTypeAttentionGenerator(ARCH, load_agaep_config(ROOT)).eval()
    candidates = build_generator_candidates(graph, samples, ARCH, counts, width)
    return graph, samples, candidates, discriminator, generator, counts


@pytest.mark.parametrize("width", [6, 10])
def test_attention_shapes_normalization_and_candidate_alignment(width: int) -> None:
    graph, _, candidates, discriminator, generator, _ = _fixture(width)
    states = discriminator(graph, candidates.seed_indices).transaction_embeddings
    scores = generator(
        graph, candidates, states, hgnn_entity_states(discriminator, graph)
    )
    assert scores.attention.shape == (2, 14)
    assert torch.allclose(scores.attention.sum(dim=1), torch.ones(2))
    assert torch.count_nonzero(scores.attention[~candidates.relation_present]) == 0
    for name in generator.names:
        positions = candidates.edge_positions[name]
        assert scores.edge_logits[name].shape == positions.shape
        assert torch.isfinite(scores.edge_logits[name]).all()
        assert torch.isfinite(scores.keep_probabilities[name]).all()
        if positions.numel():
            forward = graph[("txn", f"has_{name}", name)].edge_index
            assert torch.all(
                forward[0, positions]
                != candidates.seed_indices[candidates.edge_components[name]]
            )
            assert torch.equal(
                graph[(name, f"rev_has_{name}", "txn")].edge_index[:, positions],
                forward[:, positions].flip(0),
            )


def test_adversarial_score_path_reaches_attention_and_edge_parameters() -> None:
    graph, _, candidates, discriminator, generator, _ = _fixture()
    states = discriminator(graph, candidates.seed_indices).transaction_embeddings
    scores = generator(
        graph, candidates, states, hgnn_entity_states(discriminator, graph)
    )
    # This scalar is a score-path probe, not a perturbation or training objective.
    scores.keep_probabilities["card1"].sum().backward()
    assert generator.edge_network[0].weight.grad.abs().sum() > 0
    assert generator.attention_network[0].weight.grad.abs().sum() > 0
    assert generator.relation_embeddings.weight.grad.abs().sum() > 0
    assert generator.null_context.grad.abs().sum() > 0


def test_evaluation_is_deterministic_and_future_features_do_not_change_past() -> None:
    graph, _, candidates, discriminator, generator, _ = _fixture()
    states = discriminator(graph, candidates.seed_indices).transaction_embeddings
    entities = hgnn_entity_states(discriminator, graph)
    first = generator(graph, candidates, states, entities)
    second = generator(graph, candidates, states, entities)
    assert torch.equal(first.attention, second.attention)
    assert all(
        torch.equal(first.edge_logits[name], second.edge_logits[name])
        for name in generator.names
    )
    earlier_graph, _, earlier_candidates, _, _, _ = _fixture(future=1000.0)
    earlier_states = discriminator(
        earlier_graph, earlier_candidates.seed_indices
    ).transaction_embeddings
    earlier = generator(
        earlier_graph,
        earlier_candidates,
        earlier_states,
        hgnn_entity_states(discriminator, earlier_graph),
    )
    assert torch.equal(first.attention[0], earlier.attention[0])
    for name in generator.names:
        original = first.edge_logits[name][candidates.edge_components[name] == 0]
        changed = earlier.edge_logits[name][
            earlier_candidates.edge_components[name] == 0
        ]
        assert torch.equal(original, changed)


def test_isolated_seeds_have_zero_attention_and_no_candidates() -> None:
    graph, _, candidates, discriminator, generator, _ = _fixture(isolated=True)
    states = discriminator(graph, candidates.seed_indices).transaction_embeddings
    scores = generator(
        graph, candidates, states, hgnn_entity_states(discriminator, graph)
    )
    assert torch.count_nonzero(scores.attention) == 0
    assert all(not value.numel() for value in scores.edge_logits.values())


def test_rejects_future_history_label_input_and_mismatched_edges() -> None:
    graph, samples, _, _, _, counts = _fixture()
    samples[0].graph.transaction_offsets[1] = samples[0].graph.seed_offset
    with pytest.raises(TemporalGraphError, match="tied|future"):
        build_generator_candidates(graph, samples, ARCH, counts, 6)

    graph, samples, _, _, _, counts = _fixture()
    graph["txn"].y = torch.zeros(graph["txn"].num_nodes)
    with pytest.raises(AGAEPContractError, match="Transaction inputs"):
        build_generator_candidates(graph, samples, ARCH, counts, 6)

    graph, samples, _, _, _, counts = _fixture()
    graph[("txn", "has_card1", "card1")].edge_index[0, 0] = 1
    graph[("card1", "rev_has_card1", "txn")].edge_index[1, 0] = 1
    with pytest.raises(AGAEPContractError, match="sampled edges"):
        build_generator_candidates(graph, samples, ARCH, counts, 6)

    graph, samples, _, _, _, counts = _fixture()
    graph[("card1", "rev_has_card1", "txn")].edge_index[1, 0] = 1
    with pytest.raises(AGAEPContractError, match="reverse"):
        build_generator_candidates(graph, samples, ARCH, counts, 6)

    graph, samples, _, _, _, counts = _fixture()
    graph[("txn", "has_card1", "card1")].edge_index[1, 0] = 1
    graph[("card1", "rev_has_card1", "txn")].edge_index[0, 0] = 1
    with pytest.raises(AGAEPContractError, match="cross-seed"):
        build_generator_candidates(graph, samples, ARCH, counts, 6)


def test_rejects_current_edge_as_candidate_and_wrong_component() -> None:
    graph, _, candidates, discriminator, generator, _ = _fixture()
    states = discriminator(graph, candidates.seed_indices).transaction_embeddings
    entities = hgnn_entity_states(discriminator, graph)
    candidates.edge_positions["card1"][0] = 0  # current seed association
    with pytest.raises(AGAEPContractError, match="invalid historical"):
        generator(graph, candidates, states, entities)

    graph, _, candidates, discriminator, generator, _ = _fixture()
    states = discriminator(graph, candidates.seed_indices).transaction_embeddings
    entities = hgnn_entity_states(discriminator, graph)
    candidates.edge_positions["card1"][1] = candidates.edge_positions["card1"][0]
    with pytest.raises(AGAEPContractError, match="invalid historical"):
        generator(graph, candidates, states, entities)

    graph, _, candidates, discriminator, generator, _ = _fixture()
    states = discriminator(graph, candidates.seed_indices).transaction_embeddings
    entities = hgnn_entity_states(discriminator, graph)
    candidates.edge_components["card1"][0] = 1
    with pytest.raises(AGAEPContractError, match="invalid historical"):
        generator(graph, candidates, states, entities)
