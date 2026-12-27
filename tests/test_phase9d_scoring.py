"""Synthetic held-out replay and frozen temporal-scoring controls."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest
import torch

from fraud_detection.models.phase9a_standalone import (
    ENTITIES,
    FEATURES,
    StandaloneData,
    make_batch,
)
from fraud_detection.models.phase9d_features import (
    _heldout_features,
    _historical_features,
    _typed_entities,
    extend_temporal_index,
)
from fraud_detection.models.phase9d_scoring import SOURCE_COLUMNS, _frozen_config, run
from fraud_detection.splitting.pipeline import sha256


def _data() -> StandaloneData:
    offsets = np.array([1, 2, 2, 3], dtype=np.int64)
    entities = np.full((4, len(ENTITIES)), -1, dtype=np.int32)
    entities[:3, 0] = 0
    features = np.zeros((4, len(FEATURES)), dtype=np.float32)
    features[:, 8] = [0, 1, 1, 3]
    features[:, 9] = [0, 1, 1, 0]
    ptr = tuple(
        np.array([0, 3], dtype=np.int64) if j == 0 else np.array([0], dtype=np.int64)
        for j in range(len(ENTITIES))
    )
    rows = tuple(
        np.array([0, 1, 2], dtype=np.int32) if j == 0 else np.empty(0, dtype=np.int32)
        for j in range(len(ENTITIES))
    )
    sources = {kind: kind for kind in ENTITIES}
    counts = dict.fromkeys(ENTITIES, 0)
    counts["card1"] = 1
    manifest = {
        "entities": sources,
        "entity_counts": counts,
        "window_raw_units": 10,
        "robust_fits": {k: {"median": 1.0, "scale": 2.0} for k in ("C1", "D1", "V13")},
    }
    return StandaloneData(
        manifest,
        "hash",
        features,
        np.arange(4, dtype=np.int64),
        offsets,
        entities,
        np.array([0], dtype=np.int8),
        np.array([0, 1, 0], dtype=np.int8),
        ptr,
        rows,
        tuple(offsets[r] for r in rows),
    )


def _heldout_frame() -> pl.DataFrame:
    values = {
        "TransactionID": [4, 5, 6],
        "TransactionDT": [4, 4, 5],
        "TransactionAmt": [9.0, 0.0, 3.0],
        "ProductCD": ["C", "W", None],
        "C1": [1.0, None, 3.0],
        "D1": [2.0, 1.0, None],
        "V13": [None, 1.0, 3.0],
        "DeviceType": ["mobile", None, "desktop"],
        "identity_available": [True, False, True],
        "card1": ["A", "A", "A"],
    }
    for kind in ENTITIES[1:]:
        values[kind] = [None, None, None]
    return pl.DataFrame(values)


def test_strict_prior_feature_replay_and_no_label_input() -> None:
    data = _data()
    frame = _heldout_frame()
    history = pd.Series(["A", "A", "A", None])
    previous_v, previous_r, future_v, future_r = _historical_features(
        data.offsets,
        history,
        frame["TransactionDT"].to_numpy(),
        pd.Series(frame["card1"].to_list()),
        10,
    )
    assert previous_v.tolist() == [0, 1, 1, 3]
    assert previous_r.tolist() == [0, 1, 1, 0]
    assert future_v.tolist() == [4, 4, 6]
    assert future_r.tolist() == [3, 3, 5]
    matrix, verified = _heldout_features(frame, data, history)
    assert matrix.shape == (3, 10) and matrix.dtype == np.float32
    assert matrix[:, 8].tolist() == [4, 4, 6]
    assert matrix[:, 9].tolist() == [3, 3, 5]
    assert matrix[0, 6] == 1 and matrix[0, 7] == 1
    assert verified["prior_velocity_verified_rows"] == 4
    assert "isFraud" not in SOURCE_COLUMNS
    with pytest.raises(ValueError, match="strictly follow"):
        _historical_features(
            data.offsets, history, np.array([3, 4]), pd.Series(["A", "A"]), 10
        )


def test_frozen_typed_lookup_and_temporal_extension() -> None:
    data = _data()
    frame = _heldout_frame().with_columns(card1=pl.Series(["A", "B", None]))
    vocab = {kind: [] for kind in ENTITIES}
    vocab["card1"] = ["A"]
    ids, diagnostics = _typed_entities(frame, data, vocab)
    assert ids[:, 0].tolist() == [0, -1, -1]
    assert diagnostics["card1"] == {"known": 1, "missing": 1, "unseen": 1}
    full = extend_temporal_index(
        data,
        np.zeros((3, 10), dtype=np.float32),
        np.arange(4, 7, dtype=np.int64),
        frame["TransactionDT"].to_numpy(),
        ids,
    )
    assert full.ptr[0].tolist() == [0, 4]
    assert full.rows[0].tolist() == [0, 1, 2, 4]
    assert data.rows[0].tolist() == [0, 1, 2]
    batch = make_batch(full, np.array([4]), np.random.default_rng(42), fanout=5)
    assert batch[3][0][:, 3].tolist() == [0, 1, 1, 1]
    changed = replace(full, features=full.features.copy())
    changed.features[6] = 999
    same = make_batch(changed, np.array([4]), np.random.default_rng(42), fanout=5)
    assert torch.equal(batch[0], same[0])
    relabeled = replace(full, validation_labels=1 - full.validation_labels)
    without_labels = make_batch(
        relabeled, np.array([4]), np.random.default_rng(42), fanout=5
    )
    assert torch.equal(batch[0], without_labels[0])
    assert torch.equal(batch[3][0], without_labels[3][0])


def test_frozen_config_rejects_changes(tmp_path: Path) -> None:
    path = tmp_path / "e4_frozen_inference.json"
    config = {
        "model": "E4",
        "status": "intended_candidate_not_promoted",
        "feature_contract": {"names": list(FEATURES)},
        "inference": {
            "architecture": "standalone_v1_clean_discriminator",
            "time_rule": "strictly_earlier_raw_offset",
            "seed_components": "disconnected",
        },
        "calibrator": {"method": "platt"},
        "threshold": 0.22193047404289246,
    }
    path.write_text(json.dumps(config))
    path.with_suffix(".sha256").write_text(sha256(path) + "\n")
    assert _frozen_config(path, sha256(path))["threshold"] == config["threshold"]
    with pytest.raises(ValueError, match="checksum"):
        _frozen_config(path, "wrong")
    with pytest.raises(ValueError, match="preselected"):
        run(tmp_path, path, sha256(path), tmp_path / "output")
