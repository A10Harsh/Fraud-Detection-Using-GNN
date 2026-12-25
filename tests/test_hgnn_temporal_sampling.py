"""Synthetic Phase 7A fanout, leakage and replay sampling contracts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fraud_detection.graph.architecture import EntitySource
from fraud_detection.graph.nodes import EntityVocabulary
from fraud_detection.graph.sampling import (
    SamplingProfile,
    TemporalNeighborSampler,
    load_sampling_profiles,
    sample_positions,
    validate_sampling_config,
)
from fraud_detection.graph.temporal import (
    EntityAdjacency,
    TemporalGraphError,
    TemporalGraphIndex,
)
from fraud_detection.graph.temporal_replay import TemporalValidationReplay


def small_index(*, with_future: bool = False) -> TemporalGraphIndex:
    offsets = np.array(
        [1, 2, 2, 3, 3, 4, 5, 6] + ([7] if with_future else []), dtype=np.int64
    )
    card_refs = list(range(offsets.size))
    forward = {
        "card1": np.array([card_refs, [0] * len(card_refs)], dtype=np.int64),
        "addr2": np.array([[1, 3, 5, 7], [0, 0, 0, 0]], dtype=np.int64),
        "device": np.array([[1, 2, 6], [0, 0, 0]], dtype=np.int64),
    }
    vocabularies = {
        "card1": EntityVocabulary(
            EntitySource("card1", "card1", "integer"), {"i:1": 0}
        ),
        "addr2": EntityVocabulary(
            EntitySource("addr2", "addr2", "integer"), {"i:2": 0}
        ),
        "device": EntityVocabulary(
            EntitySource("device", "DeviceInfo", "string"), {"s:x": 0}
        ),
    }
    return TemporalGraphIndex(
        offsets, forward, {name: 1 for name in forward}, vocabularies
    )


def sampler(index: TemporalGraphIndex, fanout: int = 2) -> TemporalNeighborSampler:
    return TemporalNeighborSampler(
        index,
        SamplingProfile(
            "synthetic", {name: fanout for name in index.entity_counts}, 42
        ),
    )


def test_fanout_bounds_strict_time_and_reverse_edges() -> None:
    index = small_index()
    result = sampler(index).sample_training(5, hops=4)
    result.graph.validate()
    assert all(item.selected_references.size <= 2 for item in result.expansions)
    assert all(
        np.unique(item.selected_references).size == item.selected_references.size
        for item in result.expansions
    )
    assert np.all(result.graph.transaction_offsets[1:] < result.graph.seed_offset)
    assert 5 == result.graph.transaction_references[0]
    assert {"card1", "addr2"} <= {
        name for name, ids in result.graph.entity_indices.items() if ids.size
    }
    for name in index.entity_counts:
        forward = result.graph.edge_indices[("txn", f"has_{name}", name)]
        reverse = result.graph.edge_indices[(name, f"rev_has_{name}", "txn")]
        assert np.array_equal(reverse, forward[[1, 0]])


def test_indexed_selection_matches_full_scan_reference() -> None:
    index = small_index()
    engine = sampler(index)
    for reference in range(index.training_count):
        result = engine.sample_training(reference, hops=4)
        for expansion in result.expansions:
            full = np.array(
                [
                    txn
                    for txn, value in enumerate(
                        index.associations[expansion.entity_type]
                    )
                    if value == expansion.entity_index
                    and index.offsets[txn] < index.offsets[reference]
                ],
                dtype=np.int64,
            )
            positions = sample_positions(
                full.size,
                engine.profile.fanouts[expansion.entity_type],
                engine._generator(
                    reference,
                    expansion.round_index,
                    expansion.entity_type,
                    expansion.entity_index,
                ),
            )
            assert expansion.eligible_count == full.size
            assert np.array_equal(expansion.selected_references, full[positions])


def test_future_and_tied_rows_do_not_change_earlier_sample() -> None:
    baseline = sampler(small_index()).sample_training(5, hops=4)
    extended = sampler(small_index(with_future=True)).sample_training(5, hops=4)
    assert np.array_equal(
        baseline.graph.transaction_references, extended.graph.transaction_references
    )
    assert [
        (item.entity_type, item.selected_references.tolist())
        for item in baseline.expansions
    ] == [
        (item.entity_type, item.selected_references.tolist())
        for item in extended.expansions
    ]
    tied = sampler(small_index(), fanout=20).sample_training(3)
    assert 4 not in tied.graph.transaction_references
    assert 5 not in tied.graph.transaction_references


def test_seed_order_isolation_and_no_full_prior_materialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    index = small_index()
    engine = sampler(index)
    monkeypatch.setattr(
        EntityAdjacency, "prior", lambda *_: pytest.fail("full prior slice used")
    )
    forward = engine.sample_training_batch((3, 5))
    reverse = engine.sample_training_batch((5, 3))
    assert [item.graph.seed_reference for item in forward] == [3, 5]
    for left, right in zip(forward, reversed(reverse), strict=True):
        assert np.array_equal(
            left.graph.transaction_references, right.graph.transaction_references
        )
        assert all(
            np.array_equal(left.graph.edge_indices[key], right.graph.edge_indices[key])
            for key in left.graph.edge_indices
        )


def test_validation_missing_unseen_ties_and_frozen_vocabulary() -> None:
    index = small_index()
    replay = TemporalValidationReplay(index)
    engine = sampler(index, fanout=20)
    first = replay.make_seed(
        8, 100, 7, {"card1": 1, "addr2": None, "DeviceInfo": "new"}
    )
    second = replay.make_seed(9, 101, 7, {"card1": 1, "addr2": 2, "DeviceInfo": None})
    views = engine.sample_validation_batch(replay, (first, second), hops=4)
    assert first.state_counts == {"known": 1, "missing": 1, "unseen": 1}
    assert set(first.associations) == {"card1"}
    assert 9 not in views[0].graph.transaction_references
    assert 8 not in views[1].graph.transaction_references
    replay.commit_batch((first, second))
    later = replay.make_seed(10, 102, 8, {"card1": 1, "addr2": None, "DeviceInfo": "x"})
    assert {8, 9} <= set(
        engine.sample_validation_batch(replay, (later,))[0].graph.transaction_references
    )
    assert index.vocabularies["device"].lookup("new").state == "unseen"


def test_config_proposals_and_typed_overrides() -> None:
    root = Path(__file__).resolve().parents[1]
    profiles = load_sampling_profiles(root)
    assert {
        name: next(iter(profile.fanouts.values())) for name, profile in profiles.items()
    } == {"fanout_5": 5, "fanout_10": 10, "fanout_20": 20}
    raw = {
        "version": 1,
        "status": "proposed_unselected",
        "random_seed": 42,
        "profiles": {
            f"fanout_{value}": {"default": value, "per_relation": {"card1": value + 1}}
            for value in (5, 10, 20)
        },
    }
    assert validate_sampling_config(raw, {"card1", "device"})["fanout_5"].fanouts == {
        "card1": 6,
        "device": 5,
    }
    raw["profiles"]["fanout_5"]["per_relation"] = {"unknown": 2}
    with pytest.raises(TemporalGraphError, match="override"):
        validate_sampling_config(raw, {"card1", "device"})


def test_profile_is_frozen_and_low_degree_returns_all_eligible() -> None:
    source = {"card1": 5}
    profile = SamplingProfile("candidate", source, 42)
    source["card1"] = 20
    assert profile.fanouts["card1"] == 5
    with pytest.raises(TypeError):
        profile.fanouts["card1"] = 10
    generator = np.random.default_rng(42)
    assert sample_positions(0, 5, generator).tolist() == []
    assert sample_positions(3, 5, generator).tolist() == [0, 1, 2]
