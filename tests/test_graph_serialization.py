"""Portable graph bundle integrity with synthetic, data-free artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
import torch_geometric

from fraud_detection.graph.architecture import load_graph_architecture
from fraud_detection.graph.edges import EdgeConstructionError
from fraud_detection.graph.serialization import (
    load_portable_views,
    verify_portable_manifest,
)
from fraud_detection.splitting.pipeline import sha256


def _bundle(root: Path) -> Path:
    architecture = load_graph_architecture(Path(__file__).resolve().parents[1])
    (root / "uv.lock").write_text("synthetic locked environment\n")
    files: dict[str, dict[str, str | int]] = {}

    def record(key: str, relative: str) -> None:
        path = root / relative
        files[key] = {
            "path": relative,
            "sha256": sha256(path),
            "bytes": path.stat().st_size,
        }

    metadata = root / "artifacts/graph/nodes"
    metadata.mkdir(parents=True)
    pl.DataFrame(
        {
            "node_index": [0, 1, 2],
            "TransactionID": [10, 11, 12],
            "TransactionDT": [1, 1, 2],
        }
    ).write_parquet(metadata / "transactions.parquet")
    pl.DataFrame({"node_index": [0, 1, 2], "isFraud": [0, 1, 0]}).write_parquet(
        metadata / "labels.parquet"
    )
    record("transactions", "artifacts/graph/nodes/transactions.parquet")
    record("labels", "artifacts/graph/nodes/labels.parquet")
    edge_dir = root / "artifacts/graph/edges"
    edge_dir.mkdir(parents=True)
    vocab_dir = metadata / "vocabularies"
    vocab_dir.mkdir()
    counts = {}
    for entity in architecture.entities:
        name = entity.node_type
        has_card = name == "card1"
        vocab = pl.DataFrame(
            {
                "node_index": [0] if has_card else [],
                "normalized_token": ["i:1"] if has_card else [],
            },
            schema={"node_index": pl.Int64, "normalized_token": pl.String},
        )
        vocab.write_parquet(vocab_dir / f"{name}.parquet")
        forward = (
            np.array([[0, 2], [0, 0]], dtype=np.int64)
            if has_card
            else np.empty((2, 0), dtype=np.int64)
        )
        np.save(edge_dir / f"has_{name}.npy", forward, allow_pickle=False)
        counts[name] = vocab.height
        record(f"vocab_{name}", f"artifacts/graph/nodes/vocabularies/{name}.parquet")
        record(f"edge_{name}", f"artifacts/graph/edges/has_{name}.npy")
    feature_dir = root / "artifacts/feature_engineering/model_features"
    feature_dir.mkdir(parents=True)
    features = {}
    for variant, dimension in (("initial", 6), ("expanded", 10)):
        names = [f"feature_{i}" for i in range(dimension)]
        pl.DataFrame(
            {name: pl.Series([1.0, 2.0, 3.0], dtype=pl.Float64) for name in names}
        ).write_parquet(feature_dir / f"hgnn_{variant}.parquet")
        record(
            f"feature_{variant}",
            f"artifacts/feature_engineering/model_features/hgnn_{variant}.parquet",
        )
        features[variant] = {"dimensions": dimension, "names": names}
    manifest = {
        "schema_version": 1,
        "scope": "training_structure_only_not_causal_message_passing",
        "transaction_nodes": 3,
        "entity_counts": counts,
        "entities": [vars(entity) for entity in architecture.entities],
        "features": features,
        "time_rule": "strictly_earlier_raw_TransactionDT",
        "training_sha256": "synthetic",
        "node_manifest_sha256": "synthetic",
        "edge_manifest_sha256": "synthetic",
        "uv_lock_sha256": sha256(root / "uv.lock"),
        "versions": {
            "python": f"{sys.version_info.major}.{sys.version_info.minor}",
            "numpy": np.__version__,
            "polars": pl.__version__,
            "torch": torch.__version__,
            "torch_geometric": torch_geometric.__version__,
        },
        "files": files,
    }
    destination = root / "artifacts/graph/portable/manifest.json"
    destination.parent.mkdir(parents=True)
    destination.write_text(json.dumps(manifest))
    return destination


def test_remote_bundle_reconstructs_both_views_and_temporal_index(
    tmp_path: Path,
) -> None:
    path = _bundle(tmp_path)
    bundle = load_portable_views(tmp_path, path)
    assert {
        name: tuple(view["txn"].x.shape) for name, view in bundle.views.items()
    } == {"initial": (3, 6), "expanded": (3, 10)}
    assert bundle.labels.tolist() == [0, 1, 0]
    assert len(bundle.views["initial"].node_types) == 15
    assert len(bundle.views["initial"].edge_types) == 28
    edge = ("txn", "has_card1", "card1")
    assert (
        bundle.views["initial"][edge].edge_index.data_ptr()
        == bundle.views["expanded"][edge].edge_index.data_ptr()
    )
    assert bundle.temporal_index.retrieve_training(
        2
    ).transaction_references.tolist() == [2, 0]
    assert "y" not in bundle.views["initial"]["txn"]


def test_portable_bundle_rejects_tampering_and_bounds(tmp_path: Path) -> None:
    path = _bundle(tmp_path)
    manifest = json.loads(path.read_text())
    manifest["schema_version"] = 2
    path.write_text(json.dumps(manifest))
    with pytest.raises(EdgeConstructionError, match="schema"):
        verify_portable_manifest(tmp_path, path)
    manifest["schema_version"] = 1
    path.write_text(json.dumps(manifest))
    edge_path = tmp_path / manifest["files"]["edge_card1"]["path"]
    np.save(edge_path, np.array([[0, 2], [0, 1]], dtype=np.int64), allow_pickle=False)
    with pytest.raises(EdgeConstructionError, match="checksum"):
        verify_portable_manifest(tmp_path, path)
    manifest["files"]["edge_card1"]["sha256"] = sha256(edge_path)
    path.write_text(json.dumps(manifest))
    with pytest.raises(EdgeConstructionError, match="bounds"):
        verify_portable_manifest(tmp_path, path)


def test_portable_bundle_requires_matching_locked_environment(tmp_path: Path) -> None:
    path = _bundle(tmp_path)
    (tmp_path / "uv.lock").write_text("different lock\n")
    with pytest.raises(EdgeConstructionError, match="dependency versions or lock"):
        verify_portable_manifest(tmp_path, path)
