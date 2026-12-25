"""Checksummed offline transfer of HGNN checkpoints and MLflow provenance."""

from __future__ import annotations

import hashlib
import json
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
    """Record imported artifacts in local MLflow with the original run ID as a tag."""
    import mlflow

    manifest = import_experiment(archive, destination)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("phase7e1_hgnn_imports")
    with mlflow.start_run(run_name="imported_hgnn_remote"):
        mlflow.set_tags(
            {
                "source_mlflow_run_id": manifest["source_mlflow_run_id"],
                "bundle_manifest_sha256": manifest["bundle_manifest_sha256"],
                "scope": "imported_remote_experiment",
            }
        )
        for name in (*EXPORT_NAMES, "export_manifest.json"):
            mlflow.log_artifact(str(destination / name))
    return manifest
