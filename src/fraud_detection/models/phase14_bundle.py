"""Deterministic, label-free packaging for the frozen standalone E4 candidate."""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from fraud_detection.models.phase9a_standalone import (
    ENTITIES,
    FEATURES,
    StandaloneHGNN,
    _load_npz,
    sha256,
)

SCHEMA = "e4_inference_bundle_v2"
LEGACY_SCHEMA = "e4_inference_bundle_v1"
ZIP_TIME = (1980, 1, 1, 0, 0, 0)
# Phase 9B/C selection hash, independently pinned for portable inference.
FROZEN_E4_SHA256 = "8d73f4379189c08d8847efb6209d71a8b1a1b2c38b7f25d08b85389ca8615140"


def _json_bytes(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _read_source(root: Path) -> dict[str, bytes]:
    # Parquet packaging is an offline operation, not part of bundle loading.
    import polars as pl

    frozen = root / "models/phase9bc/evaluation/e4_frozen_inference.json"
    config_bytes = frozen.read_bytes()
    if sha256(config_bytes) != FROZEN_E4_SHA256:
        raise ValueError("Frozen E4 configuration checksum changed")
    config = json.loads(config_bytes)
    preprocessing = root / "artifacts/kaggle_training/fraud_preprocessed.zip"
    training = root / "artifacts/kaggle_training/e4_training.zip"
    if (
        sha256(preprocessing.read_bytes())
        != config["feature_contract"]["preprocessing_archive_sha256"]
    ):
        raise ValueError("Preprocessing source archive changed")
    if sha256(training.read_bytes()) != config["model_reference"]["archive_sha256"]:
        raise ValueError("E4 source archive changed")
    with zipfile.ZipFile(preprocessing) as archive:
        if archive.testzip() is not None:
            raise ValueError("Preprocessing archive CRC failed")
        selected = {
            name: archive.read(name)
            for name in (
                "manifest.json",
                "transactions.npz",
                "temporal_index.npz",
                "vocabularies.json",
            )
        }
    with zipfile.ZipFile(training) as archive:
        if archive.testzip() is not None:
            raise ValueError("Training archive CRC failed")
        selected["e4_best.pt"] = archive.read("E4/best.pt")
        selected["e4_history.json"] = archive.read("E4/history.json")
    if sha256(selected["e4_best.pt"]) != config["model_reference"]["checkpoint_sha256"]:
        raise ValueError("Frozen E4 best checkpoint changed")
    checkpoint = torch.load(
        io.BytesIO(selected["e4_best.pt"]), map_location="cpu", weights_only=True
    )
    selected["model_config.json"] = _json_bytes(
        {
            "architecture": config["inference"]["architecture"],
            "signature": checkpoint["signature"],
            "feature_dimensions": len(FEATURES),
            "entity_types": list(ENTITIES),
        }
    )
    for name in ("manifest.json", "vocabularies.json"):
        expected = config["feature_contract"][
            "preprocessing_manifest_sha256"
            if name == "manifest.json"
            else "vocabularies_sha256"
        ]
        if sha256(selected[name]) != expected:
            raise ValueError(f"Frozen {name} changed")
    arrays = _load_npz(selected["transactions.npz"])
    chunks = []
    for split in ("train", "validation"):
        frame = pl.read_parquet(
            root / f"data/splits/{split}.parquet",
            columns=["TransactionID", "TransactionDT", "card1"],
        )
        chunks.append(frame)
    history = pl.concat(chunks)
    if not np.array_equal(
        arrays["transaction_id"], history["TransactionID"].to_numpy()
    ) or not np.array_equal(arrays["offsets"], history["TransactionDT"].to_numpy()):
        raise ValueError("Raw historical card1 ID or offset alignment changed")
    selected["history_card1.json"] = _json_bytes(history["card1"].to_list())
    selected["frozen_config.json"] = config_bytes
    selected["dependencies.json"] = _json_bytes(
        {
            "python": __import__("platform").python_version(),
            "numpy": np.__version__,
            "polars": pl.__version__,
            "torch": torch.__version__,
            "mlflow-skinny": version("mlflow-skinny"),
            "uv_lock_sha256": sha256((root / "uv.lock").read_bytes()),
        }
    )
    selected["provenance.json"] = _json_bytes(
        {
            "status": "experimental_candidate_only",
            "frozen_config_sha256": FROZEN_E4_SHA256,
            "source_experiment": "E4 focal training; source run ID unavailable locally",
            "phase9a_run_id": json.loads(
                (root / "models/phase9a/full_validation/evidence.json").read_text()
            )["local_mlflow_runs"]["E4"],
            "phase9bc_run_id": json.loads(
                (root / "models/phase9bc/evaluation/mlflow_runs.json").read_text()
            )["E4"],
            "heldout_metrics_sha256": sha256(
                (root / "models/phase9d/heldout/evaluation/metrics.json").read_bytes()
            ),
        }
    )
    return selected


def package(root: Path, output: Path) -> dict:
    """Write the same ZIP bytes for unchanged inputs; never package labels."""
    payloads = _read_source(root)
    manifest = {
        "schema": SCHEMA,
        "status": "experimental_candidate_only",
        "members": {
            name: {"sha256": sha256(data), "bytes": len(data)}
            for name, data in sorted(payloads.items())
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w") as archive:
        for name, data in sorted(
            {**payloads, "bundle_manifest.json": _json_bytes(manifest)}.items()
        ):
            info = zipfile.ZipInfo(name, ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            archive.writestr(info, data, compresslevel=6)
    return manifest


@dataclass(frozen=True)
class InferenceData:
    """Label-free arrays compatible with the standalone bounded temporal sampler."""

    manifest: dict
    manifest_hash: str
    features: np.ndarray
    transaction_ids: np.ndarray
    offsets: np.ndarray
    entity_ids: np.ndarray
    ptr: tuple[np.ndarray, ...]
    rows: tuple[np.ndarray, ...]
    row_times: tuple[np.ndarray, ...]

    @property
    def train_rows(self) -> int:
        return self.manifest["train_rows"]

    @property
    def validation_rows(self) -> int:
        return self.manifest["validation_rows"]


def load_bundle(path: Path) -> tuple[StandaloneHGNN, InferenceData, dict, dict, list]:
    """Verify checksums, frozen contracts, shapes and checkpoint before loading."""
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError("Inference bundle CRC failed")
        manifest = json.loads(archive.read("bundle_manifest.json"))
        if (
            manifest.get("schema") not in (SCHEMA, LEGACY_SCHEMA)
            or manifest.get("status") != "experimental_candidate_only"
        ):
            raise ValueError("Inference bundle schema or status invalid")
        if set(archive.namelist()) != set(manifest["members"]) | {
            "bundle_manifest.json"
        }:
            raise ValueError("Inference bundle member list changed")
        payloads = {name: archive.read(name) for name in manifest["members"]}
    for name, meta in manifest["members"].items():
        if (
            sha256(payloads[name]) != meta["sha256"]
            or len(payloads[name]) != meta["bytes"]
        ):
            raise ValueError(f"Inference bundle checksum failed: {name}")
    config = json.loads(payloads["frozen_config.json"])
    if sha256(payloads["frozen_config.json"]) != FROZEN_E4_SHA256:
        raise ValueError("Frozen E4 configuration changed")
    source = json.loads(payloads["manifest.json"])
    if (
        sha256(payloads["manifest.json"])
        != config["feature_contract"]["preprocessing_manifest_sha256"]
        or sha256(payloads["vocabularies.json"])
        != config["feature_contract"]["vocabularies_sha256"]
        or sha256(payloads["e4_best.pt"])
        != config["model_reference"]["checkpoint_sha256"]
        or tuple(source["features"]) != FEATURES
        or tuple(source["entities"]) != ENTITIES
        or source["entity_counts"] != config["feature_contract"]["entity_counts"]
    ):
        raise ValueError("Frozen feature, vocabulary or checkpoint contract changed")
    for name in ("transactions.npz", "temporal_index.npz"):
        if sha256(payloads[name]) != source["sha256"][name]:
            raise ValueError(f"Preprocessing member changed: {name}")
    arrays = _load_npz(payloads["transactions.npz"])
    index = _load_npz(payloads["temporal_index.npz"])
    features, ids, offsets, codes = (
        arrays[k] for k in ("X", "transaction_id", "offsets", "entity_ids")
    )
    count = source["train_rows"] + source["validation_rows"]
    if (
        features.shape != (count, 10)
        or features.dtype != np.float32
        or ids.shape != (count,)
        or ids.dtype != np.int64
        or offsets.shape != (count,)
        or offsets.dtype != np.int64
        or codes.shape != (count, 14)
        or codes.dtype != np.int32
        or not np.isfinite(features).all()
        or np.any(offsets[1:] < offsets[:-1])
        or len(np.unique(ids)) != count
    ):
        raise ValueError("Frozen inference arrays invalid")
    ptr, rows, row_times = [], [], []
    vocab = json.loads(payloads["vocabularies.json"])
    for j, kind in enumerate(ENTITIES):
        p, r = index[kind + "_ptr"], index[kind + "_rows"]
        size = source["entity_counts"][kind]
        if (
            len(vocab[kind]) != size
            or p.shape != (size + 1,)
            or p.dtype != np.int64
            or r.dtype != np.int32
            or p[0] != 0
            or p[-1] != len(r)
            or np.any(p[1:] < p[:-1])
            or np.any((r < 0) | (r >= count))
            or np.any((codes[:, j] < -1) | (codes[:, j] >= size))
            or not np.array_equal(codes[r, j], np.repeat(np.arange(size), np.diff(p)))
            or not np.array_equal(np.sort(r), np.flatnonzero(codes[:, j] >= 0))
        ):
            raise ValueError(f"Typed temporal index invalid: {kind}")
        times = offsets[r]
        if any(np.any(np.diff(times[p[i] : p[i + 1]]) < 0) for i in range(size)):
            raise ValueError(f"Temporal index unsorted: {kind}")
        ptr.append(p)
        rows.append(r)
        row_times.append(times)
    history_cards = json.loads(payloads["history_card1.json"])
    if len(history_cards) != count:
        raise ValueError("Historical card1 alignment invalid")
    checkpoint = torch.load(
        io.BytesIO(payloads["e4_best.pt"]), map_location="cpu", weights_only=True
    )
    history = json.loads(payloads["e4_history.json"])
    signature = checkpoint.get("signature", {})
    if manifest["schema"] == SCHEMA:
        model_config = json.loads(payloads["model_config.json"])
        if (
            model_config.get("architecture") != config["inference"]["architecture"]
            or model_config.get("signature") != signature
            or model_config.get("feature_dimensions") != len(FEATURES)
            or tuple(model_config.get("entity_types", ())) != ENTITIES
        ):
            raise ValueError("Packaged E4 model configuration changed")
    if (
        checkpoint.get("name") != "E4"
        or signature.get("manifest") != sha256(payloads["manifest.json"])
        or signature.get("loss") != "focal"
        or signature.get("batch") != 256
        or signature.get("fanout") != 5
        or signature.get("hidden") != 64
        or checkpoint.get("history") != history[: checkpoint.get("epoch", 0)]
        or checkpoint.get("best_ap") != history[checkpoint["epoch"] - 1]["ap"]
    ):
        raise ValueError("E4 checkpoint provenance invalid")
    model = StandaloneHGNN([source["entity_counts"][kind] for kind in ENTITIES])
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    data = InferenceData(
        source,
        sha256(payloads["manifest.json"]),
        features,
        ids,
        offsets,
        codes,
        tuple(ptr),
        tuple(rows),
        tuple(row_times),
    )
    return model, data, config, vocab, history_cards


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Package frozen experimental E4 inference"
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/phase14/e4_inference_bundle.zip")
    )
    args = parser.parse_args()
    package(args.root, args.output)


if __name__ == "__main__":
    main()
