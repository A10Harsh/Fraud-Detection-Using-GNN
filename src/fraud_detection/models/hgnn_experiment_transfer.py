"""Checksummed offline transfer of HGNN checkpoints and MLflow provenance."""

from __future__ import annotations

import hashlib
import json
import math
import zipfile
from pathlib import Path
from typing import Any

from fraud_detection.models.hgnn import HGNNContractError
from fraud_detection.splitting.pipeline import sha256

EXPORT_NAMES = (
    "best.pt",
    "latest.pt",
    "history.json",
    "summary.json",
    "provenance.json",
)


def export_experiment(run_dir: Path, archive: Path) -> dict[str, Any]:
    """Export a completed trusted run without bundling graph or private input data."""
    files = {}
    for name in EXPORT_NAMES:
        path = run_dir / name
        if not path.is_file():
            raise HGNNContractError(f"Experiment export lacks {name}")
        files[name] = {"sha256": sha256(path), "bytes": path.stat().st_size}
    provenance = json.loads((run_dir / "provenance.json").read_text())
    if not provenance.get("mlflow_run_id") or not provenance.get(
        "bundle_manifest_sha256"
    ):
        raise HGNNContractError("Experiment provenance is incomplete")
    manifest = {
        "schema_version": 1,
        "source_mlflow_run_id": provenance["mlflow_run_id"],
        "bundle_manifest_sha256": provenance["bundle_manifest_sha256"],
        "files": files,
    }
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as output:
        output.writestr("export_manifest.json", json.dumps(manifest, sort_keys=True))
        for name in EXPORT_NAMES:
            output.write(run_dir / name, name)
    return manifest


def import_experiment(archive: Path, destination: Path) -> dict[str, Any]:
    """Verify an offline archive and retain original run identity and hashes."""
    with zipfile.ZipFile(archive) as source:
        members = source.namelist()
        if len(members) != len(EXPORT_NAMES) + 1 or set(members) != set(
            EXPORT_NAMES
        ) | {"export_manifest.json"}:
            raise HGNNContractError("Experiment export members changed")
        manifest = json.loads(source.read("export_manifest.json"))
        if manifest.get("schema_version") != 1 or set(manifest.get("files", {})) != set(
            EXPORT_NAMES
        ):
            raise HGNNContractError("Experiment export schema changed")
        for name in EXPORT_NAMES:
            payload = source.read(name)
            record = manifest["files"][name]
            if (
                len(payload) != record["bytes"]
                or hashlib.sha256(payload).hexdigest() != record["sha256"]
            ):
                raise HGNNContractError(f"Experiment export checksum changed: {name}")
        provenance = json.loads(source.read("provenance.json"))
        if (
            provenance.get("mlflow_run_id") != manifest["source_mlflow_run_id"]
            or provenance.get("bundle_manifest_sha256")
            != manifest["bundle_manifest_sha256"]
        ):
            raise HGNNContractError("Experiment export provenance changed")
        destination.mkdir(parents=True, exist_ok=True)
        for name in EXPORT_NAMES:
            (destination / name).write_bytes(source.read(name))
        (destination / "export_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
    return manifest


def import_to_mlflow(
    archive: Path, destination: Path, tracking_uri: str
) -> dict[str, Any]:
    """Record checked artifacts, metrics and source identity in local MLflow."""
    import mlflow

    manifest = import_experiment(archive, destination)
    summary = json.loads((destination / "summary.json").read_text())
    history = json.loads((destination / "history.json").read_text())
    provenance = json.loads((destination / "provenance.json").read_text())
    epochs = [record["epoch"] for record in history]
    best = next(
        (record for record in history if record["epoch"] == summary["best_epoch"]),
        None,
    )
    if (
        summary["mlflow_run_id"] != manifest["source_mlflow_run_id"]
        or provenance["mlflow_run_id"] != manifest["source_mlflow_run_id"]
        or summary.get("experiment") != provenance.get("experiment")
        or summary.get("baseline_best_sha256") != provenance.get("baseline_best_sha256")
        or not provenance.get("git_commit")
        or not history
        or epochs != list(range(1, len(history) + 1))
        or best is None
        or not math.isfinite(summary["best_validation_ap"])
        or best["validation"]["average_precision"] != summary["best_validation_ap"]
    ):
        raise HGNNContractError("Experiment metrics or source provenance disagree")
    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.tracking.MlflowClient()
    experiment_name = (
        "phase8_agaep_imports"
        if provenance.get("experiment") in {"E3", "E4"}
        else "phase7e1_hgnn_imports"
    )
    if client.get_experiment_by_name(experiment_name) is None:
        client.create_experiment(
            experiment_name,
            artifact_location=(destination.parent / "mlflow_artifacts")
            .resolve()
            .as_uri(),
        )
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name="imported_remote_experiment"):
        mlflow.set_tags(
            {
                "source_mlflow_run_id": manifest["source_mlflow_run_id"],
                "source_git_commit": provenance["git_commit"],
                "bundle_manifest_sha256": manifest["bundle_manifest_sha256"],
                "training_sha256": provenance["training_sha256"],
                "validation_sha256": provenance["validation_sha256"],
                "scope": "imported_remote_experiment",
                "experiment": provenance.get("experiment", "E1"),
                "baseline_best_sha256": provenance.get("baseline_best_sha256", ""),
                "baseline_mlflow_run_id": provenance.get("baseline_mlflow_run_id", ""),
            }
        )
        mlflow.log_params(provenance["config"])
        mlflow.log_metrics(
            {
                name: summary[name]
                for name in (
                    "best_epoch",
                    "best_validation_ap",
                    "training_seeds",
                    "validation_rows",
                    "runtime_seconds",
                    "peak_rss_bytes",
                )
            }
        )
        for record in history:
            step = record["epoch"]
            for split in ("train", "validation"):
                mlflow.log_metrics(
                    {
                        f"{split}_{name}": value
                        for name, value in record[split].items()
                        if type(value) in (int, float)
                    },
                    step=step,
                )
        for name in (*EXPORT_NAMES, "export_manifest.json"):
            mlflow.log_artifact(str(destination / name))
    return manifest
