"""Synthetic remote bundle, validation replay and experiment transfer contracts."""

from __future__ import annotations

import json
import tomllib
import zipfile
from pathlib import Path

import mlflow
import polars as pl
import pytest

from fraud_detection.graph.serialization import load_portable_views
from fraud_detection.models.hgnn import HGNNContractError
from fraud_detection.models.hgnn_experiment_transfer import (
    EXPORT_NAMES,
    export_experiment,
    import_experiment,
    import_to_mlflow,
)
from fraud_detection.models.hgnn_remote_bundle import (
    CONFIG_PATHS,
    RemoteBundleError,
    build_remote_bundle,
    verify_remote_bundle,
)
from fraud_detection.models.hgnn_remote_training import load_remote_validation
from fraud_detection.splitting.pipeline import sha256
from test_graph_serialization import _bundle

ROOT = Path(__file__).resolve().parents[1]


def _synthetic_remote(root: Path) -> Path:
    graph_path = _bundle(root)
    graph = json.loads(graph_path.read_text())
    for relative in CONFIG_PATHS:
        path = root / relative
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        source = ROOT / relative
        path.write_bytes(source.read_bytes() if source.exists() else b"{}\n")
    folder = root / "artifacts/hgnn/validation"
    folder.mkdir(parents=True)
    replay = {
        "TransactionID": [20, 21, 22],
        "TransactionDT": [3, 3, 4],
        **{item["source_column"]: [None, None, None] for item in graph["entities"]},
    }
    replay["card1"] = [1.0, 2.0, None]
    pl.DataFrame(replay).write_parquet(folder / "replay.parquet")
    pl.DataFrame({"TransactionID": [20, 21, 22], "isFraud": [0, 1, 0]}).write_parquet(
        folder / "labels.parquet"
    )
    files = {}
    for variant, width in (("initial", 6), ("expanded", 10)):
        names = graph["features"][variant]["names"]
        assert len(names) == width
        values = {name: [float(i)] * 3 for i, name in enumerate(names)}
        pl.DataFrame(values).write_parquet(folder / f"{variant}.parquet")
    for name in ("initial", "expanded", "replay", "labels"):
        path = folder / f"{name}.parquet"
        files[name] = {
            "path": str(path.relative_to(root)),
            "sha256": sha256(path),
            "bytes": path.stat().st_size,
        }
    manifest = {
        "schema_version": 1,
        "training_sha256": graph["training_sha256"],
        "validation_sha256": "synthetic-validation",
        "time_rule": "strictly_earlier_raw_TransactionDT_ties_batch_before_update",
        "rows": 3,
        "first_offset": 3,
        "last_offset": 4,
        "files": files,
        "numerical_fit_sha256": sha256(
            root / "artifacts/feature_engineering/numerical/hgnn_fitted.json"
        ),
        "categorical_fit_sha256": sha256(
            root / "artifacts/feature_engineering/categorical/fitted_categories.json"
        ),
        "historical_config_sha256": sha256(root / "configs/features/historical.yaml"),
        "feature_config_sha256": sha256(root / "configs/features/model_features.yaml"),
    }
    (folder / "manifest.json").write_text(json.dumps(manifest))
    destination = root / "copy"
    build_remote_bundle(root, destination)
    return destination


def test_remote_bundle_replay_and_checksum_guard(tmp_path: Path) -> None:
    copied = _synthetic_remote(tmp_path)
    assert len(verify_remote_bundle(copied)["files"]) == 50
    graph = load_portable_views(copied)
    validation = load_remote_validation(copied, graph, "expanded")
    assert validation.feature_rows.shape == (6, 10)
    assert validation.labels.tolist() == [0, 1, 0]
    assert [len(group) for group in validation.tied_batches] == [2, 1]
    assert validation.tied_batches[0][0].associations == {"card1": 0}
    assert validation.tied_batches[0][1].lookups["card1"].state == "unseen"
    assert validation.tied_batches[1][0].lookups["card1"].state == "missing"
    limited = load_remote_validation(copied, graph, "initial", limit=2)
    assert limited.feature_rows.shape == (5, 6)
    path = copied / "artifacts/hgnn/validation/expanded.parquet"
    path.write_bytes(b"changed")
    with pytest.raises(RemoteBundleError, match="checksum"):
        verify_remote_bundle(copied)
    with pytest.raises(HGNNContractError, match="checksum"):
        load_remote_validation(copied, graph, "expanded")


def test_bundle_excludes_raw_and_test_paths(tmp_path: Path) -> None:
    copied = _synthetic_remote(tmp_path)
    manifest = json.loads((copied / "bundle_manifest.json").read_text())
    assert not any(
        path.startswith("data/") or "test" in Path(path).parts
        for path in manifest["files"]
    )
    manifest["files"]["data/splits/test.parquet"] = {"sha256": "x", "bytes": 1}
    (copied / "bundle_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(RemoteBundleError, match="membership"):
        verify_remote_bundle(copied)


def test_remote_validation_rejects_id_and_time_misalignment(tmp_path: Path) -> None:
    copied = _synthetic_remote(tmp_path)
    graph = load_portable_views(copied)
    labels_path = copied / "artifacts/hgnn/validation/labels.parquet"
    pl.DataFrame({"TransactionID": [21, 20, 22], "isFraud": [0, 1, 0]}).write_parquet(
        labels_path
    )
    manifest_path = copied / "artifacts/hgnn/validation/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["files"]["labels"]["sha256"] = sha256(labels_path)
    manifest["files"]["labels"]["bytes"] = labels_path.stat().st_size
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(HGNNContractError, match="alignment"):
        load_remote_validation(copied, graph, "expanded")
    pl.DataFrame({"TransactionID": [20, 21, 22], "isFraud": [0, 1, 0]}).write_parquet(
        labels_path
    )
    manifest["files"]["labels"]["sha256"] = sha256(labels_path)
    manifest["files"]["labels"]["bytes"] = labels_path.stat().st_size
    replay_path = copied / "artifacts/hgnn/validation/replay.parquet"
    pl.read_parquet(replay_path).with_columns(
        pl.lit(2).alias("TransactionDT")
    ).write_parquet(replay_path)
    manifest["files"]["replay"]["sha256"] = sha256(replay_path)
    manifest["files"]["replay"]["bytes"] = replay_path.stat().st_size
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(HGNNContractError, match="alignment"):
        load_remote_validation(copied, graph, "expanded")


def test_experiment_export_import_retains_provenance(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    for name in EXPORT_NAMES:
        (run / name).write_bytes(b"checkpoint" if name.endswith(".pt") else b"{}")
    (run / "provenance.json").write_text(
        json.dumps({"mlflow_run_id": "remote-123", "bundle_manifest_sha256": "a" * 64})
    )
    archive = tmp_path / "export.zip"
    exported = export_experiment(run, archive)
    imported = import_experiment(archive, tmp_path / "imported")
    assert imported == exported
    imported_bytes = (tmp_path / "imported/provenance.json").read_bytes()
    assert imported_bytes == (run / "provenance.json").read_bytes()
    with zipfile.ZipFile(archive, "a") as output:
        output.writestr("extra.txt", "unapproved")
    with pytest.raises(HGNNContractError, match="members"):
        import_experiment(archive, tmp_path / "tampered")


def test_mlflow_import_records_verified_metrics_and_artifacts(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    for name in ("best.pt", "latest.pt"):
        (run / name).write_bytes(name.encode())
    (run / "summary.json").write_text(
        json.dumps(
            {
                "mlflow_run_id": "remote-456",
                "best_epoch": 2,
                "best_validation_ap": 0.25,
                "training_seeds": 8,
                "validation_rows": 4,
                "runtime_seconds": 1.5,
                "peak_rss_bytes": 1024,
            }
        )
    )
    (run / "history.json").write_text(
        json.dumps(
            [
                {
                    "epoch": step,
                    "train": {"average_precision": 0.3},
                    "validation": {"average_precision": value},
                }
                for step, value in ((1, 0.2), (2, 0.25))
            ]
        )
    )
    (run / "provenance.json").write_text(
        json.dumps(
            {
                "mlflow_run_id": "remote-456",
                "bundle_manifest_sha256": "a" * 64,
                "git_commit": "b" * 40,
                "training_sha256": "c" * 64,
                "validation_sha256": "d" * 64,
                "config": {"feature_variant": "expanded"},
            }
        )
    )
    archive = tmp_path / "experiment.zip"
    export_experiment(run, archive)
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    original_uri = mlflow.get_tracking_uri()
    try:
        imported = import_to_mlflow(archive, tmp_path / "imported", tracking_uri)
        client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
        experiment = client.get_experiment_by_name("phase7e1_hgnn_imports")
        assert experiment is not None
        runs = client.search_runs([experiment.experiment_id])
        assert len(runs) == 1
        recorded = runs[0]
        assert imported["source_mlflow_run_id"] == "remote-456"
        assert recorded.data.tags["source_git_commit"] == "b" * 40
        assert recorded.data.metrics["best_validation_ap"] == 0.25
        assert recorded.data.metrics["validation_average_precision"] == 0.25
        assert recorded.data.params["feature_variant"] == "expanded"
        assert {item.path for item in client.list_artifacts(recorded.info.run_id)} == {
            *EXPORT_NAMES,
            "export_manifest.json",
        }
        changed_summary = json.loads((run / "summary.json").read_text())
        changed_summary["best_validation_ap"] = 0.9
        (run / "summary.json").write_text(json.dumps(changed_summary))
        changed_archive = tmp_path / "inconsistent.zip"
        export_experiment(run, changed_archive)
        with pytest.raises(HGNNContractError, match="metrics"):
            import_to_mlflow(changed_archive, tmp_path / "inconsistent", tracking_uri)
    finally:
        mlflow.set_tracking_uri(original_uri)


def test_locked_linux_amd64_remote_stack() -> None:
    with (ROOT / "uv.lock").open("rb") as stream:
        packages = {item["name"]: item for item in tomllib.load(stream)["package"]}
    assert packages["torch"]["version"] == "2.15.0"
    assert packages["torch-geometric"]["version"] == "2.8.1"
    assert any(
        "cp311-cp311-manylinux_2_28_x86_64.whl" in wheel["url"]
        for wheel in packages["torch"]["wheels"]
    )
    assert any(
        dependency["name"] == "nvidia-cudnn-cu13"
        and dependency["marker"] == "sys_platform == 'linux'"
        for dependency in packages["torch"]["dependencies"]
    )
    with (ROOT / "pyproject.toml").open("rb") as stream:
        groups = tomllib.load(stream)["dependency-groups"]
    assert {"training", "feature-engineering", "xgboost-cpu"} <= set(groups)
