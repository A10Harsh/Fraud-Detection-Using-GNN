"""Phase 8C paired budgeted ST gates and weighted HGNN gradient checks."""

from __future__ import annotations

from dataclasses import replace
from math import floor

import pytest
import torch
from torch_geometric.data import Batch

from fraud_detection.graph.sampling import SampledNeighborhood
from fraud_detection.models.agaep_contract import AGAEPContractError
from fraud_detection.models.agaep_generator import (
    EdgeTypeAttentionGenerator,
    GeneratorCandidates,
    GeneratorScores,
    build_generator_candidates,
    hgnn_entity_states,
)
from fraud_detection.models.agaep_perturbation import (
    _projected_straight_through,
    identity_edge_weights,
    sample_perturbed_edges,
)
from fraud_detection.models.hgnn import HGNN, HGNNContractError
from test_agaep_generator import ARCH, _fixture


def _scores(
    width: int = 6, *, isolated: bool = False, future: float = 9.0
) -> tuple[
    Batch,
    tuple[SampledNeighborhood, ...],
    GeneratorCandidates,
    HGNN,
    EdgeTypeAttentionGenerator,
    dict[str, int],
    GeneratorScores,
]:
    graph, samples, candidates, discriminator, generator, counts = _fixture(
        width, isolated=isolated, future=future
    )
    states = discriminator(graph, candidates.seed_indices).transaction_embeddings
    scores = generator(
        graph, candidates, states, hgnn_entity_states(discriminator, graph)
    )
    return graph, samples, candidates, discriminator, generator, counts, scores


@pytest.mark.parametrize("width", [6, 10])
def test_identity_weights_match_vanilla_hgnn(width: int) -> None:
    graph, _, candidates, model, _, _, _ = _scores(width)
    unweighted = model(graph, candidates.seed_indices)
    identity = model(
        graph,
        candidates.seed_indices,
        edge_weights=identity_edge_weights(graph, ARCH),
    )
    assert torch.allclose(identity.logits, unweighted.logits, atol=1e-6, rtol=1e-5)
    assert torch.allclose(
        identity.transaction_embeddings,
        unweighted.transaction_embeddings,
        atol=1e-6,
        rtol=1e-5,
    )


def test_per_seed_budget_projection_protects_current_and_pairs_reverse_edges() -> None:
    graph, _, candidates, model, _, counts, scores = _scores()
    original = {
        relation: edge.clone() for relation, edge in graph.edge_index_dict.items()
    }
    zero_probabilities = {
        name: torch.zeros_like(values)
        for name, values in scores.keep_probabilities.items()
    }
    forced = replace(scores, keep_probabilities=zero_probabilities)
    perturbation = sample_perturbed_edges(
        graph,
        candidates,
        forced,
        ARCH,
        counts,
        6,
        max_removed_fraction=0.5,
        random_seed=13,
    )
    assert perturbation.candidate_counts == (5, 7)
    assert perturbation.removed_counts == tuple(
        floor(0.5 * count) for count in perturbation.candidate_counts
    )
    for entity in ARCH.entities:
        name = entity.node_type
        forward = ("txn", f"has_{name}", name)
        reverse = (name, f"rev_has_{name}", "txn")
        weights = perturbation.edge_weights[forward]
        assert perturbation.edge_weights[reverse] is weights
        assert torch.equal(graph[forward].edge_index, original[forward])
        assert torch.equal(graph[reverse].edge_index, original[reverse])
        if weights.numel():
            source = graph[forward].edge_index[0]
            component = graph["txn"].batch[source]
            protected = source == candidates.seed_indices[component]
            assert torch.all(weights[protected] == 1)
    output = model(
        graph, candidates.seed_indices, edge_weights=perturbation.edge_weights
    )
    assert torch.isfinite(output.logits).all()


def test_discriminator_logit_gradient_reaches_generator_through_edge_weights() -> None:
    graph, _, candidates, model, generator, counts, scores = _scores()
    scores.keep_probabilities["card1"].retain_grad()
    perturbation = sample_perturbed_edges(
        graph,
        candidates,
        scores,
        ARCH,
        counts,
        6,
        max_removed_fraction=0.5,
        random_seed=0,
    )
    logits = model(
        graph, candidates.seed_indices, edge_weights=perturbation.edge_weights
    ).logits
    logits.sum().backward()
    assert scores.keep_probabilities["card1"].grad.abs().sum() > 0
    assert generator.edge_network[0].weight.grad.abs().sum() > 0
    assert generator.attention_network[0].weight.grad.abs().sum() > 0
    assert generator.relation_embeddings.weight.grad.abs().sum() > 0
    assert torch.isfinite(generator.edge_network[0].weight.grad).all()


def test_straight_through_surrogate_has_unit_probability_derivative() -> None:
    probabilities = torch.tensor([0.2, 0.4, 0.6], requires_grad=True)
    gates, hard = _projected_straight_through(
        probabilities, 1, torch.Generator().manual_seed(4)
    )
    assert torch.equal(gates.detach(), hard)
    assert int((hard == 0).sum()) <= 1
    gates.sum().backward()
    assert torch.equal(probabilities.grad, torch.ones_like(probabilities))


def test_zero_neighbor_denominator_and_isolated_components_are_finite() -> None:
    graph, _, candidates, model, _, counts, scores = _scores()
    forced = replace(
        scores,
        keep_probabilities={
            name: torch.zeros_like(values)
            for name, values in scores.keep_probabilities.items()
        },
    )
    perturbation = sample_perturbed_edges(
        graph,
        candidates,
        forced,
        ARCH,
        counts,
        6,
        max_removed_fraction=1,
        random_seed=7,
    )
    assert perturbation.removed_counts == perturbation.candidate_counts
    assert torch.isfinite(
        model(
            graph, candidates.seed_indices, edge_weights=perturbation.edge_weights
        ).logits
    ).all()

    graph, _, candidates, model, _, counts, scores = _scores(isolated=True)
    empty = sample_perturbed_edges(
        graph,
        candidates,
        scores,
        ARCH,
        counts,
        6,
        max_removed_fraction=0.5,
        random_seed=7,
    )
    assert empty.candidate_counts == (0, 0)
    assert empty.removed_counts == (0, 0)
    assert torch.isfinite(
        model(graph, candidates.seed_indices, edge_weights=empty.edge_weights).logits
    ).all()


def test_seed_keyed_masks_are_stable_when_batch_order_changes() -> None:
    graph, samples, candidates, model, generator, counts, scores = _scores()
    first = sample_perturbed_edges(
        graph,
        candidates,
        scores,
        ARCH,
        counts,
        6,
        max_removed_fraction=0.5,
        random_seed=31,
    )
    reordered_graph = Batch.from_data_list(list(reversed(graph.to_data_list())))
    reordered_samples = tuple(reversed(samples))
    reordered_candidates = build_generator_candidates(
        reordered_graph, reordered_samples, ARCH, counts, 6
    )
    reordered_states = model(
        reordered_graph, reordered_candidates.seed_indices
    ).transaction_embeddings
    reordered_scores = generator(
        reordered_graph,
        reordered_candidates,
        reordered_states,
        hgnn_entity_states(model, reordered_graph),
    )
    second = sample_perturbed_edges(
        reordered_graph,
        reordered_candidates,
        reordered_scores,
        ARCH,
        counts,
        6,
        max_removed_fraction=0.5,
        random_seed=31,
    )
    for name in generator.names:
        for component in range(2):
            first_mask = first.hard_keep[name][
                candidates.edge_components[name] == component
            ]
            second_mask = second.hard_keep[name][
                reordered_candidates.edge_components[name] == 1 - component
            ]
            assert torch.equal(first_mask, second_mask)


def test_future_change_cannot_modify_earlier_perturbed_seed_output() -> None:
    def result(future: float) -> torch.Tensor:
        graph, _, candidates, model, generator, counts, scores = _scores(future=future)
        perturbation = sample_perturbed_edges(
            graph,
            candidates,
            scores,
            ARCH,
            counts,
            6,
            max_removed_fraction=0.5,
            random_seed=19,
        )
        return model(
            graph, candidates.seed_indices, edge_weights=perturbation.edge_weights
        ).logits[0]

    assert torch.allclose(result(9.0), result(1000.0), atol=1e-6, rtol=1e-5)


def test_rejects_temporal_violation_cross_component_edge_and_asymmetric_weights() -> (
    None
):
    graph, _, candidates, _, _, counts, scores = _scores()
    candidates.transaction_offsets[1] = candidates.seed_offsets[0]
    with pytest.raises(AGAEPContractError, match="time-ineligible"):
        sample_perturbed_edges(
            graph,
            candidates,
            scores,
            ARCH,
            counts,
            6,
            max_removed_fraction=0.5,
            random_seed=1,
        )

    graph, _, candidates, _, _, counts, scores = _scores()
    graph[("txn", "has_card1", "card1")].edge_index[1, 0] = 1
    graph[("card1", "rev_has_card1", "txn")].edge_index[0, 0] = 1
    with pytest.raises(AGAEPContractError, match="cross-seed"):
        sample_perturbed_edges(
            graph,
            candidates,
            scores,
            ARCH,
            counts,
            6,
            max_removed_fraction=0.5,
            random_seed=1,
        )

    graph, _, candidates, model, _, _, _ = _scores()
    weights = identity_edge_weights(graph, ARCH)
    weights[("card1", "rev_has_card1", "txn")] = weights[
        ("txn", "has_card1", "card1")
    ].clone()
    with pytest.raises(HGNNContractError, match="unpaired"):
        model(graph, candidates.seed_indices, edge_weights=weights)


def test_weighted_hgnn_rejects_seed_removal_and_nonfinite_weights() -> None:
    graph, _, candidates, model, _, _, _ = _scores()
    forward = ("txn", "has_card1", "card1")
    reverse = ("card1", "rev_has_card1", "txn")
    weights = identity_edge_weights(graph, ARCH)
    altered = weights[forward].clone()
    altered[0] = 0
    weights[forward] = altered
    weights[reverse] = altered
    with pytest.raises(HGNNContractError, match="current seed"):
        model(graph, candidates.seed_indices, edge_weights=weights)

    weights = identity_edge_weights(graph, ARCH)
    altered = weights[forward].clone()
    altered[1] = float("nan")
    weights[forward] = altered
    weights[reverse] = altered
    with pytest.raises(HGNNContractError, match="invalid"):
        model(graph, candidates.seed_indices, edge_weights=weights)


@pytest.mark.parametrize("fraction", [-0.1, 1.1, float("nan")])
def test_rejects_invalid_budget(fraction: float) -> None:
    graph, _, candidates, _, _, counts, scores = _scores()
    with pytest.raises(AGAEPContractError, match="finite budget"):
        sample_perturbed_edges(
            graph,
            candidates,
            scores,
            ARCH,
            counts,
            6,
            max_removed_fraction=fraction,
            random_seed=1,
        )
