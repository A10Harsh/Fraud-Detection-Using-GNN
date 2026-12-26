"""Explicit remote HGNN entry point over a verified, CPU-resident input bundle."""

from __future__ import annotations

import argparse
import json
import platform
import resource
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import polars as pl
import torch
import torch_geometric

from fraud_detection.graph.architecture import load_graph_architecture
from fraud_detection.graph.sampling import (
    TemporalNeighborSampler,
    load_sampling_profiles,
)
from fraud_detection.graph.serialization import PortableGraphBundle, load_portable_views
from fraud_detection.graph.temporal_replay import (
    TemporalValidationReplay,
    validation_batches,
)
from fraud_detection.models.hgnn import HGNN, HGNNContractError, load_hgnn_config
from fraud_detection.models.hgnn_remote_bundle import verify_remote_bundle
from fraud_detection.models.hgnn_training import fit_hgnn, select_device
from fraud_detection.models.hgnn_training_config import (
    HGNNTrainingConfig,
    load_training_config,
    validate_training_config,
)
from fraud_detection.models.hgnn_validation_data import ValidationInputs
from fraud_detection.splitting.pipeline import sha256


def load_remote_validation(
    root: Path, bundle: PortableGraphBundle, variant: str, limit: int | None = None
) -> ValidationInputs:
    """Load checked full or bounded validation rows without refitting preprocessors."""
    manifest = json.loads(
        (root / "artifacts/hgnn/validation/manifest.json").read_text()
    )
    if (
        manifest["schema_version"] != 1
        or manifest["training_sha256"] != bundle.manifest["training_sha256"]
        or manifest["time_rule"]
        != "strictly_earlier_raw_TransactionDT_ties_batch_before_update"
        or variant not in {"initial", "expanded"}
    ):
        raise HGNNContractError("Remote validation provenance changed")
    for name, path in (
        ("numerical_fit", "artifacts/feature_engineering/numerical/hgnn_fitted.json"),
        (
            "categorical_fit",
            "artifacts/feature_engineering/categorical/fitted_categories.json",
        ),
        ("historical_config", "configs/features/historical.yaml"),
        ("feature_config", "configs/features/model_features.yaml"),
    ):
        if sha256(root / path) != manifest[f"{name}_sha256"]:
            raise HGNNContractError(f"Frozen {name} provenance changed")
    frames = {}
    for name, record in manifest["files"].items():
        path = root / record["path"]
        if path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
            raise HGNNContractError(f"Remote validation {name} checksum changed")
        frames[name] = pl.read_parquet(path)
    replay_rows = frames["replay"]
    labels = frames["labels"]
    matrix = frames[variant]
    expected_names = tuple(bundle.manifest["features"][variant]["names"])
    count = manifest["rows"]
    if (
        any(frame.height != count for frame in frames.values())
        or matrix.columns != list(expected_names)
        or labels.columns != ["TransactionID", "isFraud"]
        or replay_rows["TransactionID"].to_list() != labels["TransactionID"].to_list()
        or replay_rows["TransactionDT"].min() != manifest["first_offset"]
        or replay_rows["TransactionDT"].max() != manifest["last_offset"]
        or replay_rows["TransactionDT"].min() <= bundle.temporal_index.offsets[-1]
        or replay_rows.sort("TransactionDT", "TransactionID")["TransactionID"].to_list()
        != replay_rows["TransactionID"].to_list()
        or labels["isFraud"].null_count()
        or set(labels["isFraud"].unique().to_list()) - {0, 1}
    ):
        raise HGNNContractError("Remote validation alignment or chronology changed")
    if limit is not None:
        if limit < 2 or limit > count:
            raise HGNNContractError("Validation limit is outside the available rows")
        replay_rows, labels, matrix = (
            replay_rows.head(limit),
            labels.head(limit),
            matrix.head(limit),
        )
    values = torch.from_numpy(matrix.to_numpy().astype(np.float32, copy=True))
    if not torch.isfinite(values).all():
        raise HGNNContractError("Remote validation features are non-finite")
    replay = TemporalValidationReplay(bundle.temporal_index)
    groups = tuple(validation_batches(replay_rows, replay))
    base = bundle.temporal_index.training_count
    if [seed.reference for group in groups for seed in group] != list(
        range(base, base + replay_rows.height)
    ):
        raise HGNNContractError("Remote validation references changed")
    return ValidationInputs(
        torch.cat((bundle.views[variant]["txn"].x, values)),
        torch.from_numpy(labels["isFraud"].to_numpy().astype(np.int64, copy=True)),
        groups,
        base,
        expected_names,
        bundle.manifest["training_sha256"],
    )


def run_remote_training(
    root: Path,
    output: Path,
    config: HGNNTrainingConfig,
    *,
    max_training_seeds: int | None = None,
    max_validation_rows: int | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Train only when invoked explicitly; keep graph storage on host memory."""
    started = time.perf_counter()
    remote_manifest = verify_remote_bundle(root)
    bundle = load_portable_views(root)
    architecture = load_graph_architecture(root)
    model_config = load_hgnn_config(root)
    profile = load_sampling_profiles(root)[config.fanout_profile]
    sampler = TemporalNeighborSampler(bundle.temporal_index, profile)
    references = list(range(bundle.temporal_index.training_count))
    if max_training_seeds is not None:
        if max_training_seeds < 2 or max_training_seeds > len(references):
            raise HGNNContractError("Training seed limit is invalid")
        references = np.linspace(
            0, len(references) - 1, max_training_seeds, dtype=np.int64
        ).tolist()
    validation = load_remote_validation(
        root, bundle, config.feature_variant, max_validation_rows
    )
    if (
        torch.unique(bundle.labels[references]).numel() != 2
        or torch.unique(validation.labels).numel() != 2
    ):
        raise HGNNContractError(
            "Training and validation windows each need both classes for AP/ROC-AUC"
        )
    device = select_device(config.device)
    torch.manual_seed(config.random_seed)
    model = HGNN(
        architecture,
        bundle.manifest["entity_counts"],
        len(validation.feature_names),
        model_config,
    )
    output.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(output / 'mlflow.db').resolve()}")
    experiment = mlflow.get_experiment_by_name("phase7e1_hgnn_remote")
    if experiment is None:
        mlflow.create_experiment(
            "phase7e1_hgnn_remote",
            artifact_location=(output / "mlflow_artifacts").resolve().as_uri(),
        )
    mlflow.set_experiment("phase7e1_hgnn_remote")
    fingerprint = ":".join(
        (
            remote_manifest["training_sha256"],
            remote_manifest["validation_sha256"],
            sha256(root / "bundle_manifest.json"),
        )
    )
    candidates = (Path(__file__).resolve().parents[3], Path.cwd())
    source_root = next((path for path in candidates if (path / ".git").exists()), None)
    if source_root is None:
        raise HGNNContractError("Pinned source Git checkout is unavailable")
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=source_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=source_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    with mlflow.start_run(
        run_name=f"{config.feature_variant}_{config.fanout_profile}"
    ) as run:
        mlflow.log_params(
            {
                **asdict(config),
                "training_seeds": len(references),
                "validation_rows": validation.labels.numel(),
                "model_hidden_dim": model_config.hidden_dim,
            }
        )
        mlflow.set_tags(
            {
                "scope": "remote_hgnn_experiment_no_test_data",
                "python": platform.python_version(),
                "machine": platform.machine(),
                "torch": torch.__version__,
                "torch_geometric": torch_geometric.__version__,
                "device": str(device),
                "git_commit": commit,
                "git_dirty": str(dirty),
            }
        )
        provenance = {
            "bundle_manifest_sha256": sha256(root / "bundle_manifest.json"),
            "training_sha256": remote_manifest["training_sha256"],
            "validation_sha256": remote_manifest["validation_sha256"],
            "config": asdict(config),
            "model": asdict(model_config),
            "bounded_training_seeds": max_training_seeds,
            "bounded_validation_rows": max_validation_rows,
            "mlflow_run_id": run.info.run_id,
            "git_commit": commit,
            "git_dirty": dirty,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "polars": pl.__version__,
            "torch": torch.__version__,
            "torch_geometric": torch_geometric.__version__,
        }
        (output / "provenance.json").write_text(
            json.dumps(provenance, indent=2, sort_keys=True) + "\n"
        )
        result = fit_hgnn(
            model,
            sampler,
            architecture,
            bundle.views[config.feature_variant]["txn"].x,
            bundle.labels,
            references,
            validation,
            config,
            output,
            fingerprint=fingerprint,
            resume=resume,
        )
        for record in result.history:
            mlflow.log_metric(
                "validation_average_precision",
                float(record["validation"]["average_precision"]),
                step=int(record["epoch"]),
            )
        for path in (
            result.best_checkpoint,
            result.latest_checkpoint,
            output / "history.json",
            output / "provenance.json",
        ):
            mlflow.log_artifact(str(path))
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        summary = {
            "best_epoch": result.best_epoch,
            "best_validation_ap": result.best_validation_ap,
            "training_seeds": len(references),
            "validation_rows": validation.labels.numel(),
            "runtime_seconds": time.perf_counter() - started,
            "peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024,
            "mlflow_run_id": run.info.run_id,
            "device": str(device),
        }
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        mlflow.log_artifact(str(output / "summary.json"))
        return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Explicit verified HGNN remote training"
    )
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--feature-variant", choices=("initial", "expanded"), default="expanded"
    )
    parser.add_argument(
        "--fanout-profile",
        choices=("fanout_5", "fanout_10", "fanout_20"),
        default="fanout_5",
    )
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), required=True)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument(
        "--settings", type=Path, help="JSON overrides for validated training settings"
    )
    parser.add_argument("--max-training-seeds", type=int)
    parser.add_argument("--max-validation-rows", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    settings = asdict(load_training_config(args.bundle))
    if args.settings is not None:
        overrides = json.loads(args.settings.read_text())
        if not isinstance(overrides, dict) or set(overrides) - set(settings):
            raise HGNNContractError("Remote settings contain unknown training keys")
        settings.update(overrides)
    settings.update(
        feature_variant=args.feature_variant,
        fanout_profile=args.fanout_profile,
        device=args.device,
    )
    settings.update(
        {
            name: value
            for name in ("batch_size", "epochs", "learning_rate")
            if (value := getattr(args, name)) is not None
        }
    )
    config = validate_training_config(
        {"version": 1, "status": "experimental_unselected", **settings}
    )
    print(
        json.dumps(
            run_remote_training(
                args.bundle,
                args.output,
                config,
                max_training_seeds=args.max_training_seeds,
                max_validation_rows=args.max_validation_rows,
                resume=args.resume,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
