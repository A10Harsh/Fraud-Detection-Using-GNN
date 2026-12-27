"""Minimal checksummed input bundle for isolated remote HGNN training."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from fraud_detection.errors import DataValidationError
from fraud_detection.splitting.pipeline import sha256


class RemoteBundleError(DataValidationError):
    """Raised when a remote training input is incomplete or has changed."""


CONFIG_PATHS = (
    "configs/graph/architecture.yaml",
    "configs/features/feature_contract.yaml",
    "configs/features/preprocessing.yaml",
    "configs/features/model_features.yaml",
    "configs/features/historical.yaml",
    "configs/models/hgnn.yaml",
    "configs/models/agaep_hgnn.yaml",
    "configs/hgnn/temporal_sampling.yaml",
    "configs/hgnn/training.yaml",
    "configs/agaep/training.yaml",
    "artifacts/feature_engineering/numerical/hgnn_fitted.json",
    "artifacts/feature_engineering/categorical/fitted_categories.json",
    "pyproject.toml",
    "uv.lock",
)


def _safe_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise RemoteBundleError(f"Missing or unsafe bundle file: {relative}")
    return path


def verify_remote_bundle(root: Path) -> dict[str, Any]:
    """Check every included byte and enforce the training/validation-only scope."""
    manifest_path = _safe_path(root, "bundle_manifest.json")
    manifest = json.loads(manifest_path.read_text())
    if (
        manifest.get("schema_version") != 1
        or manifest.get("scope") != "training_and_chronological_validation_only"
        or not isinstance(manifest.get("files"), dict)
    ):
        raise RemoteBundleError("Remote bundle schema or scope changed")
    graph = json.loads(
        _safe_path(root, "artifacts/graph/portable/manifest.json").read_text()
    )
    validation = json.loads(
        _safe_path(root, "artifacts/hgnn/validation/manifest.json").read_text()
    )
    required = set(CONFIG_PATHS) | {
        "artifacts/graph/portable/manifest.json",
        "artifacts/hgnn/validation/manifest.json",
        *(item["path"] for item in graph["files"].values()),
        *(item["path"] for item in validation["files"].values()),
    }
    if (
        set(manifest["files"]) != required
        or manifest["training_sha256"] != graph["training_sha256"]
        or manifest["training_sha256"] != validation["training_sha256"]
        or manifest["validation_sha256"] != validation["validation_sha256"]
        or manifest["uv_lock_sha256"] != graph["uv_lock_sha256"]
    ):
        raise RemoteBundleError("Remote bundle membership or lineage changed")
    for relative, record in manifest["files"].items():
        file_path = _safe_path(root, relative)
        if (
            record != {"sha256": sha256(file_path), "bytes": file_path.stat().st_size}
            or "test" in Path(relative).parts
            or relative.startswith("data/")
        ):
            raise RemoteBundleError(
                f"Remote bundle checksum or scope changed: {relative}"
            )
    return manifest


def build_remote_bundle(source: Path, destination: Path) -> dict[str, Any]:
    """Copy only portable graph, frozen fits, validation replay and configurations."""
    graph = json.loads((source / "artifacts/graph/portable/manifest.json").read_text())
    validation = json.loads(
        (source / "artifacts/hgnn/validation/manifest.json").read_text()
    )
    if graph["training_sha256"] != validation["training_sha256"]:
        raise RemoteBundleError("Training graph and validation lineage disagree")
    paths = sorted(
        set(CONFIG_PATHS)
        | {
            "artifacts/graph/portable/manifest.json",
            "artifacts/hgnn/validation/manifest.json",
            *(item["path"] for item in graph["files"].values()),
            *(item["path"] for item in validation["files"].values()),
        }
    )
    destination.mkdir(parents=True, exist_ok=True)
    records = {}
    for relative in paths:
        original = _safe_path(source, relative)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, target)
        records[relative] = {"sha256": sha256(target), "bytes": target.stat().st_size}
    manifest = {
        "schema_version": 1,
        "scope": "training_and_chronological_validation_only",
        "training_sha256": graph["training_sha256"],
        "validation_sha256": validation["validation_sha256"],
        "uv_lock_sha256": sha256(destination / "uv.lock"),
        "files": records,
    }
    (destination / "bundle_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    return verify_remote_bundle(destination)


def main() -> None:
    from fraud_detection.eda.access import repository_root

    root = repository_root(Path.cwd())
    manifest = build_remote_bundle(root, root / "artifacts/hgnn/kaggle_bundle")
    print(f"Bundled {len(manifest['files'])} verified input files")


if __name__ == "__main__":
    main()
