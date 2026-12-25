"""Focused causal graph retrieval and frozen validation replay contracts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from fraud_detection.graph.architecture import EntitySource
from fraud_detection.graph.nodes import EntityVocabulary
from fraud_detection.graph.temporal import TemporalGraphError, TemporalGraphIndex
from fraud_detection.graph.temporal_pipeline import diagnostic_positions
from fraud_detection.graph.temporal_replay import (
    TemporalValidationReplay,
    load_validation_rows,
    validation_batches,
)
from fraud_detection.splitting.pipeline import sha256


def graph() -> TemporalGraphIndex:
    offsets = np.array([1, 2, 3, 4, 4, 5], dtype=np.int64)
    card = np.array([[0, 1, 3, 4, 5], [0, 0, 0, 0, 0]], dtype=np.int64)
    device = np.array([[1, 2, 5], [0, 0, 0]], dtype=np.int64)
    vocabularies = {
        "card1": EntityVocabulary(
            EntitySource("card1", "card1", "integer"), {"i:1": 0}
        ),
        "device": EntityVocabulary(
            EntitySource("device", "DeviceInfo", "string"), {"s:x": 0}
        ),
    }
    return TemporalGraphIndex(
        offsets,
        {"card1": card, "device": device},
        {"card1": 1, "device": 1},
        vocabularies,
    )


def reference_history(index: TemporalGraphIndex, seed: int, hops: int) -> set[int]:
    """Plain full scan for small fixtures, independent of the CSR lookup."""
    cutoff = index.offsets[seed]
    reached = {seed}
    frontier = {seed}
    for _ in range(hops // 2):
        connected = set()
        for current in frontier:
            for name, association in index.training_associations(current).items():
                connected.update(
                    txn
                    for txn, entity in enumerate(index.associations[name])
                    if entity == association and index.offsets[txn] < cutoff
                )
        frontier = connected - reached
        reached |= frontier
    return reached - {seed}


def test_multihop_strict_cutoff_and_reference_match() -> None:
    index = graph()
    for seed in range(index.training_count):
        for hops in (2, 4):
            result = index.retrieve_training(seed, hops=hops)
            assert set(result.transaction_references[1:]) == reference_history(
                index, seed, hops
            )
            assert np.all(result.transaction_offsets[1:] < index.offsets[seed])
            result.validate()
    assert set(index.retrieve_training(3, hops=2).transaction_references) == {0, 1, 3}
    assert set(index.retrieve_training(3, hops=4).transaction_references) == {
        0,
        1,
        2,
        3,
    }


def test_future_changes_do_not_change_earlier_neighborhood() -> None:
    original = graph().retrieve_training(3, hops=4)
    index = graph()
    changed_future = TemporalGraphIndex(
        index.offsets,
        {
            "card1": np.array([[0, 1, 3, 4], [0, 0, 0, 0]], dtype=np.int64),
            "device": np.array([[1, 2, 5], [0, 0, 0]], dtype=np.int64),
        },
        index.entity_counts,
        index.vocabularies,
    )
    assert np.array_equal(
        original.transaction_references,
        changed_future.retrieve_training(3, hops=4).transaction_references,
    )
    extended = TemporalGraphIndex(
        np.append(index.offsets, 6),
        {
            name: np.column_stack(
                (
                    np.stack((np.flatnonzero(values >= 0), values[values >= 0])),
                    [[6], [0]],
                )
            )
            for name, values in index.associations.items()
        },
        index.entity_counts,
        index.vocabularies,
    )
    later = extended.retrieve_training(3, hops=4)
    assert np.array_equal(original.transaction_references, later.transaction_references)
    assert all(
        np.array_equal(original.edge_indices[key], later.edge_indices[key])
        for key in original.edge_indices
    )


def test_tied_validation_rows_are_isolated_and_frozen() -> None:
    index = graph()
    replay = TemporalValidationReplay(index)
    first = replay.make_seed(6, 20, 6, {"card1": 1, "DeviceInfo": "new"})
    tied = replay.make_seed(7, 21, 6, {"card1": 1, "DeviceInfo": None})
    assert first.state_counts == {"known": 1, "missing": 0, "unseen": 1}
    assert tied.state_counts == {"known": 1, "missing": 1, "unseen": 0}
    before = replay.neighborhoods_for_batch((first, tied), hops=4)
    assert 7 not in before[0].transaction_references
    assert 6 not in before[1].transaction_references
    replay.commit_batch((first, tied))
    assert index.vocabularies["device"].lookup("new").state == "unseen"
    later = replay.make_seed(8, 22, 7, {"card1": 1, "DeviceInfo": "x"})
    history = replay.neighborhoods_for_batch((later,))[0]
    assert {6, 7} <= set(history.transaction_references)
    assert all(
        np.array_equal(history.edge_indices[key], history.edge_indices[key])
        for key in history.edge_indices
    )
    with pytest.raises(TemporalGraphError):
        replay.commit_batch((first,))


def test_row_shuffle_keeps_canonical_replay_references() -> None:
    rows = pl.DataFrame(
        {
            "TransactionID": [22, 20, 21],
            "TransactionDT": [7, 6, 6],
            "card1": [1.0, 1.0, None],
            "DeviceInfo": ["x", "new", "x"],
        }
    )

    def replay_order(frame: pl.DataFrame) -> list[tuple[int, int]]:
        return [
            (seed.reference, seed.transaction_id)
            for batch in validation_batches(frame, TemporalValidationReplay(graph()))
            for seed in batch
        ]

    assert replay_order(rows) == replay_order(rows.reverse())
    assert replay_order(rows) == [(6, 20), (7, 21), (8, 22)]


def test_invalid_hops_and_diagnostic_positions() -> None:
    with pytest.raises(TemporalGraphError):
        graph().retrieve_training(3, hops=3)
    assert diagnostic_positions(8) == [0, 2, 4, 6, 7]


def test_validation_loader_checks_split_hash_without_loading_labels(
    tmp_path: Path,
) -> None:
    split_dir = tmp_path / "data/splits"
    split_dir.mkdir(parents=True)
    path = split_dir / "validation.parquet"
    pl.DataFrame(
        {
            "TransactionID": [21, 20],
            "TransactionDT": [7, 6],
            "isFraud": [1, 0],
            "identity_available": [True, False],
            "card1": [1.0, 1.0],
            "DeviceInfo": ["x", "new"],
        }
    ).write_parquet(path)
    manifest = {
        "splits": {"validation": {"sha256": sha256(path), "transaction_count": 2}}
    }
    (split_dir / "split_metrics.json").write_text(json.dumps(manifest))
    rows = load_validation_rows(tmp_path, graph())
    assert rows.columns == ["TransactionID", "TransactionDT", "card1", "DeviceInfo"]
    assert rows["TransactionID"].to_list() == [20, 21]
    manifest["splits"]["validation"]["sha256"] = "invalid"
    (split_dir / "split_metrics.json").write_text(json.dumps(manifest))
    with pytest.raises(TemporalGraphError, match="fingerprint"):
        load_validation_rows(tmp_path, graph())
