"""Data-free checks for the standalone Kaggle checkpoint inference contract."""

from __future__ import annotations

import io
import json
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from fraud_detection.models.phase9a_inference import load_checkpoints
from fraud_detection.models.phase9a_standalone import (
    ENTITIES,
    FEATURES,
    StandaloneGenerator,
    StandaloneHGNN,
    load_data,
    make_batch,
    sha256,
)


def _npz(**arrays: np.ndarray) -> bytes:
    target = io.BytesIO()
    np.savez_compressed(target, **arrays)
    return target.getvalue()


def _data_archive(path: Path) -> None:
    offsets = np.array([1, 2, 2, 3], dtype=np.int64)
    codes = np.full((4, len(ENTITIES)), -1, dtype=np.int32)
    codes[:, 0] = 0
    codes[0, :] = 0
    index = {}
    for kind in ENTITIES:
        index[kind + "_ptr"] = np.array([0, 4 if kind == "card1" else 1])
        index[kind + "_rows"] = (
            np.arange(4, dtype=np.int32)
            if kind == "card1"
            else np.array([0], dtype=np.int32)
        )
    payloads = {
        "transactions.npz": _npz(
            X=np.zeros((4, 10), dtype=np.float32),
            transaction_id=np.arange(4, dtype=np.int64),
            offsets=offsets,
            entity_ids=codes,
        ),
        "labels.npz": _npz(
            train=np.array([0], dtype=np.int8),
            validation=np.array([0, 1, 0], dtype=np.int8),
        ),
        "temporal_index.npz": _npz(**index),
        "vocabularies.json": json.dumps(
            {kind: ["token"] for kind in ENTITIES}
        ).encode(),
    }
    manifest = {
        "schema": "standalone_v1",
        "train_rows": 1,
        "validation_rows": 3,
        "features": list(FEATURES),
        "entities": dict.fromkeys(ENTITIES, "source"),
        "entity_counts": dict.fromkeys(ENTITIES, 1),
        "missing_or_unseen_code": -1,
        "sha256": {name: sha256(value) for name, value in payloads.items()},
    }
    with zipfile.ZipFile(path, "w") as archive:
        for name, value in payloads.items():
            archive.writestr(name, value)
        archive.writestr("manifest.json", json.dumps(manifest))


def test_archive_checksums_and_strict_temporal_seed_isolation(tmp_path: Path) -> None:
    path = tmp_path / "fraud_preprocessed.zip"
    _data_archive(path)
    data = load_data(path)
    batch = make_batch(data, np.array([1, 2]), np.random.default_rng(42), fanout=5)
    assert batch[0].shape == (4, 10)
    assert batch[1].tolist() == [0, 2]
    assert batch[3][0][:, 2].tolist() == [0, 0, 1, 1]
    assert batch[3][0][:, 3].tolist() == [0, 1, 0, 1]
    # The time-3 future row and the other tied seed cannot enter either view.
    assert batch[3][0].shape == (4, 4)
    repeated = make_batch(data, np.array([1, 2]), np.random.default_rng(42), 5)
    assert torch.equal(batch[3][0], repeated[3][0])
    future_features = data.features.copy()
    future_features[3] = 999
    changed = replace(data, features=future_features)
    earlier = make_batch(changed, np.array([1, 2]), np.random.default_rng(42), 5)
    assert torch.equal(batch[0], earlier[0])
    with zipfile.ZipFile(path) as archive:
        payloads = {name: archive.read(name) for name in archive.namelist()}
    payloads["labels.npz"] += b"tampered"
    with zipfile.ZipFile(path, "w") as archive:
        for name, value in payloads.items():
            archive.writestr(name, value)
    with pytest.raises(ValueError, match="checksum"):
        load_data(path)


def _checkpoint_bytes(name: str, signature: dict, baseline_hash: str | None) -> bytes:
    history = [
        {
            "epoch": 1,
            "ap": 0.2,
            "roc_auc": 0.5,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
        }
    ]
    checkpoint = {
        "name": name,
        "signature": signature,
        "baseline_hash": baseline_hash,
        "epoch": 1,
        "history": history,
        "best_ap": 0.2,
        "model": StandaloneHGNN([1] * len(ENTITIES)).state_dict(),
        "gen": None if name == "E1" else StandaloneGenerator().state_dict(),
    }
    target = io.BytesIO()
    torch.save(checkpoint, target)
    return target.getvalue()


def test_checkpoint_provenance_and_model_loading(tmp_path: Path) -> None:
    _data_archive(tmp_path / "fraud_preprocessed.zip")
    data = load_data(tmp_path / "fraud_preprocessed.zip")
    signature = {
        "manifest": data.manifest_hash,
        "full": True,
        "batch": 256,
        "fanout": 5,
        "hidden": 64,
        "seed": 42,
        "lr": 0.001,
        "gen_lr": 0.001,
        "budget": 0.2,
        "adv_weight": 1.0,
    }
    e1 = _checkpoint_bytes("E1", signature, None)
    baseline_hash = sha256(e1)
    checkpoints = {
        "E1": e1,
        "E3": _checkpoint_bytes("E3", signature, baseline_hash),
        "E4": _checkpoint_bytes(
            "E4",
            {**signature, "loss": "focal", "alpha": 0.75, "gamma": 2.0, "patience": 5},
            baseline_hash,
        ),
    }
    for zip_name, names in (
        ("full_training.zip", ("E1", "E3")),
        ("e4_training.zip", ("E4",)),
    ):
        with zipfile.ZipFile(tmp_path / zip_name, "w") as archive:
            for name in names:
                archive.writestr(f"{name}/best.pt", checkpoints[name])
                archive.writestr(f"{name}/latest.pt", checkpoints[name])
                archive.writestr(
                    f"{name}/history.json",
                    json.dumps(
                        [
                            {
                                "epoch": 1,
                                "ap": 0.2,
                                "roc_auc": 0.5,
                                "precision": 0.0,
                                "recall": 0.0,
                                "f1": 0.0,
                            }
                        ]
                    ),
                )
    models, provenance = load_checkpoints(tmp_path, data)
    assert set(models) == {"E1", "E3", "E4"}
    assert provenance["E3"]["baseline_hash"] == provenance["E1"]["checkpoint_sha256"]
    batch = make_batch(data, np.array([1, 2]), np.random.default_rng(42))
    for model in models.values():
        output = model(batch)
        assert output.shape == (2,) and torch.isfinite(output).all()
    archive_path = tmp_path / "e4_training.zip"
    with zipfile.ZipFile(archive_path) as archive:
        payloads = {name: archive.read(name) for name in archive.namelist()}
    broken = torch.load(io.BytesIO(payloads["E4/best.pt"]), weights_only=True)
    broken["signature"]["fanout"] = 10
    target = io.BytesIO()
    torch.save(broken, target)
    payloads["E4/best.pt"] = target.getvalue()
    with zipfile.ZipFile(archive_path, "w") as archive:
        for name, value in payloads.items():
            archive.writestr(name, value)
    with pytest.raises(ValueError, match="configuration"):
        load_checkpoints(tmp_path, data)
