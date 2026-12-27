"""Synthetic checks for frozen, chronological and isolated E4 inference."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

from fraud_detection.models.phase9a_standalone import ENTITIES
from fraud_detection.models.phase14_bundle import InferenceData, load_bundle
from fraud_detection.models.phase14_inference import E4InferenceEngine


class SeedFeatureModel(torch.nn.Module):
    """Expose seed feature values so temporal feature handling is observable."""

    def forward(self, batch: tuple) -> torch.Tensor:
        return batch[0][batch[1], 8]


def engine() -> E4InferenceEngine:
    instance = E4InferenceEngine.__new__(E4InferenceEngine)
    codes = np.full((2, len(ENTITIES)), -1, dtype=np.int32)
    codes[:, 0] = 0
    instance.data = InferenceData(
        {
            "train_rows": 2,
            "validation_rows": 0,
            "window_raw_units": 10,
            "entities": {kind: kind for kind in ENTITIES},
            "robust_fits": {
                name: {"median": 0, "scale": 1} for name in ("C1", "D1", "V13")
            },
        },
        "synthetic",
        np.zeros((2, 10), dtype=np.float32),
        np.array([1, 2], dtype=np.int64),
        np.array([1, 2], dtype=np.int64),
        codes,
        (np.array([0, 2], dtype=np.int64),)
        + tuple(np.array([0], dtype=np.int64) for _ in ENTITIES[1:]),
        (np.array([0, 1], dtype=np.int32),)
        + tuple(np.array([], dtype=np.int32) for _ in ENTITIES[1:]),
        (np.array([1, 2], dtype=np.int64),)
        + tuple(np.array([], dtype=np.int64) for _ in ENTITIES[1:]),
    )
    instance.model = SeedFeatureModel()
    instance.config = {
        "inference": {"fanout": 5},
        "calibrator": {"method": "platt", "coefficient": 1, "intercept": 0},
        "threshold": 0.5,
    }
    instance.model_version = "synthetic-v1"
    instance.rng = np.random.default_rng(1041)
    instance.history_times = [1, 2]
    instance.history_cards = [1000, 1000]
    instance.features = [row for row in instance.data.features]
    instance.entity_ids = [row for row in codes]
    instance.dynamic_rows = [dict() for _ in ENTITIES]
    instance.vocab = [{1000: 0}] + [dict() for _ in ENTITIES[1:]]
    instance.card_times = {1000: [1, 2]}
    instance.seen_ids = {1, 2}
    return instance


def record(identifier: int, offset: int, card: int | None = 1000) -> dict:
    value = {
        "TransactionID": identifier,
        "TransactionDT": offset,
        "TransactionAmt": 1.0,
        "identity_available": False,
        "C1": None,
        "D1": None,
        "V13": None,
        "ProductCD": "W",
        "DeviceType": None,
        "card1": card,
    }
    value.update({kind: None for kind in ENTITIES if kind != "card1"})
    return value


def test_single_and_batch_equivalent_under_same_history() -> None:
    single, batch = engine(), engine()
    separate = [single.score_one(record(3, 3)), single.score_one(record(4, 4))]
    together = batch.score_batch([record(3, 3), record(4, 4)])
    assert separate == together
    assert [item["raw_score"] for item in together] == [2.0, 3.0]
    assert all(item["model_version"] == "synthetic-v1" for item in together)


def test_tied_transactions_do_not_update_each_other() -> None:
    instance = engine()
    scores = instance.score_batch([record(3, 3), record(4, 3)])
    assert [item["raw_score"] for item in scores] == [2.0, 2.0]
    with pytest.raises(ValueError, match="later than history"):
        instance.score_one(record(5, 3))


def test_missing_and_unseen_are_distinct_without_shared_nodes() -> None:
    instance = engine()
    results = instance.score_batch([record(3, 3, None), record(4, 3, 9999)])
    assert [row["entity_status"]["card1"] for row in results] == ["missing", "unseen"]
    assert instance.dynamic_rows[0] == {}
    assert all(row["raw_score"] == 2.0 for row in results)


def test_future_and_duplicate_input_rejected() -> None:
    instance = engine()
    with pytest.raises(ValueError, match="chronological"):
        instance.score_batch([record(3, 4), record(4, 3)])
    with pytest.raises(ValueError, match="unique"):
        instance.score_batch([record(3, 3), record(3, 4)])
    assert instance.history_times == [1, 2]


def test_missing_source_field_and_label_rejected() -> None:
    instance = engine()
    incomplete = record(3, 3)
    del incomplete["card3"]
    with pytest.raises(ValueError, match="absent"):
        instance.score_one(incomplete)
    labeled = record(3, 3)
    labeled["isFraud"] = 1
    with pytest.raises(ValueError, match="label forbidden"):
        instance.score_one(labeled)
    fractional_time = record(3, 3)
    fractional_time["TransactionDT"] = 3.5
    with pytest.raises(ValueError, match="must be integers"):
        instance.score_one(fractional_time)
    string_identity = record(3, 3)
    string_identity["identity_available"] = "false"
    with pytest.raises(ValueError, match="must be Boolean"):
        instance.score_one(string_identity)


def test_sampled_components_isolated_and_future_excluded() -> None:
    instance = engine()
    instance.features.append(np.zeros(10, dtype=np.float32))
    instance.history_times.append(5)
    instance.dynamic_rows[0][0] = [2]
    features = [np.zeros(10, dtype=np.float32) for _ in range(2)]
    codes = [np.array([0] + [-1] * 13, dtype=np.int32) for _ in range(2)]
    batch = instance._sample_batch(features, codes, offset=3)
    edge = batch[3][0].numpy()
    assert len(edge) == 6  # Two seed edges and two earlier rows per component.
    assert set(edge[:, 2]) == {0, 1}
    assert set(edge[:, 1]) == {0, 1}  # Local entity nodes remain separate.
    assert len(batch[0]) == 6  # Future row at offset 5 is absent.


def test_bundle_member_tampering_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bad.zip"
    manifest = {
        "schema": "e4_inference_bundle_v1",
        "status": "experimental_candidate_only",
        "members": {"frozen_config.json": {"sha256": "0" * 64, "bytes": 2}},
    }
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("bundle_manifest.json", json.dumps(manifest))
        archive.writestr("frozen_config.json", "{}")
    with pytest.raises(ValueError, match="checksum failed"):
        load_bundle(path)
