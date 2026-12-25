"""Frozen-data HGNN smoke entry point and local MLflow provenance."""

from __future__ import annotations

import json
import platform
import resource
import subprocess
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import polars as pl
import sklearn
import torch
import torch_geometric

from fraud_detection.eda.access import repository_root, scan_validation
from fraud_detection.features.assembly import (
    assemble_model_features,
    load_model_feature_config,
)
from fraud_detection.features.categorical import load_fitted_categorical
from fraud_detection.features.contracts import load_contract
from fraud_detection.features.numerical import load_fitted_numerical
from fraud_detection.features.preprocessing import load_preprocessing_plan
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
from fraud_detection.models.hgnn_training import TrainingResult, fit_hgnn
from fraud_detection.models.hgnn_training_config import load_training_config
from fraud_detection.models.hgnn_validation_data import (
    ValidationInputs,
    prepare_validation_inputs,
)
from fraud_detection.splitting.pipeline import sha256


def load_initial_validation_window(
    root: Path, bundle: PortableGraphBundle, limit: int
) -> ValidationInputs:
    """Transform a bounded chronological validation prefix with frozen train fits."""
    if limit < 2:
        raise HGNNContractError("Validation smoke window needs at least two rows")
    split_path = root / "data/splits/validation.parquet"
    split_manifest = json.loads((root / "data/splits/split_metrics.json").read_text())
    if sha256(split_path) != split_manifest["splits"]["validation"]["sha256"]:
        raise HGNNContractError("Chronological validation split hash changed")
    definitions = load_contract(root / "configs/features/feature_contract.yaml")
    plan = load_preprocessing_plan(
        root / "configs/features/preprocessing.yaml", definitions
    )
    specs = load_model_feature_config(
        root / "configs/features/model_features.yaml", plan
    )
    training_hash = bundle.manifest["training_sha256"]
    contract_hash = sha256(root / "configs/features/feature_contract.yaml")
    numerical = load_fitted_numerical(
        root / "artifacts/feature_engineering/numerical/hgnn_fitted.json",
        plan,
        expected_train_sha256=training_hash,
        expected_contract_sha256=contract_hash,
    )
    categorical = load_fitted_categorical(
        root / "artifacts/feature_engineering/categorical/fitted_categories.json",
        plan,
        expected_train_sha256=training_hash,
        expected_contract_sha256=contract_hash,
    )
    sources = {
        "TransactionID",
        "TransactionDT",
        "isFraud",
        *numerical.source_columns,
        *categorical.source_columns,
        *(entity.source_column for entity in load_graph_architecture(root).entities),
    }
    frame = (
        scan_validation(split_path)
        .select(sorted(sources))
        .head(limit)
        .collect()
        .sort("TransactionDT", "TransactionID")
    )
    replay = TemporalValidationReplay(bundle.temporal_index)
    groups = tuple(validation_batches(frame, replay))
    transform_frame = frame.select(
        "TransactionID",
        *sorted(set(numerical.source_columns) | set(categorical.source_columns)),
    )
    assembled = assemble_model_features(
        transform_frame,
        pl.DataFrame(),
        plan,
        numerical,
        categorical,
        specs["hgnn_initial"],
    )
    return prepare_validation_inputs(
        bundle,
        "initial",
        assembled,
        numerical,
        categorical,
        groups,
        torch.from_numpy(frame["isFraud"].to_numpy().astype(np.int64, copy=True)),
    )


def _git_provenance(root: Path) -> dict[str, str | bool]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    return {"commit": commit, "dirty": dirty}


def run_small_cpu_smoke(root: Path) -> dict[str, Any]:
    """Fit 64 fixed seeds for two epochs against 128 natural validation rows."""
    began = time.perf_counter()
    bundle = load_portable_views(root)
    architecture = load_graph_architecture(root)
    model_config = load_hgnn_config(root)
    config = replace(
        load_training_config(root), device="cpu", feature_variant="initial"
    )
    profile = load_sampling_profiles(root)[config.fanout_profile]
    sampler = TemporalNeighborSampler(bundle.temporal_index, profile)
    validation = load_initial_validation_window(root, bundle, 128)
    train_references = np.linspace(
        0, sampler.index.training_count - 1, 64, dtype=np.int64
    ).tolist()
    torch.manual_seed(config.random_seed)
    model = HGNN(architecture, bundle.manifest["entity_counts"], 6, model_config)
    hashes = {
        "portable_manifest": sha256(root / "artifacts/graph/portable/manifest.json"),
        "train_split": bundle.manifest["training_sha256"],
        "validation_split": sha256(root / "data/splits/validation.parquet"),
        "hgnn_config": sha256(root / "configs/models/hgnn.yaml"),
        "training_config": sha256(root / "configs/hgnn/training.yaml"),
        "sampling_config": sha256(root / "configs/hgnn/temporal_sampling.yaml"),
        "numerical_fit": sha256(
            root / "artifacts/feature_engineering/numerical/hgnn_fitted.json"
        ),
        "categorical_fit": sha256(
            root / "artifacts/feature_engineering/categorical/fitted_categories.json"
        ),
        "uv_lock": sha256(root / "uv.lock"),
    }
    fingerprint = ":".join((validation.training_sha256, *hashes.values()))
    git = _git_provenance(root)
    output = root / "models/hgnn/phase7d_smoke"
    output.mkdir(parents=True, exist_ok=True)
    tracking_db = output / "mlflow.db"
    mlflow.set_tracking_uri(f"sqlite:///{tracking_db.resolve()}")
    client = mlflow.tracking.MlflowClient()
    experiment = "phase7d_hgnn_bounded_cpu_smoke"
    if client.get_experiment_by_name(experiment) is None:
        client.create_experiment(
            experiment,
            artifact_location=(output / "mlflow_artifacts").resolve().as_uri(),
        )
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name="initial_64_train_128_validation") as run:
        mlflow.log_params(
            {
                **asdict(config),
                "model_hidden_dim": model_config.hidden_dim,
                "model_layers": model_config.layers,
                "training_seed_count": len(train_references),
                "validation_row_count": 128,
            }
        )
        mlflow.set_tags(
            {
                "scope": "bounded_cpu_smoke_not_full_training",
                "git_commit": git["commit"],
                "git_dirty": str(git["dirty"]),
                "python": platform.python_version(),
                "machine": platform.machine(),
                "numpy": np.__version__,
                "polars": pl.__version__,
                "scikit_learn": sklearn.__version__,
                "torch": torch.__version__,
                "torch_geometric": torch_geometric.__version__,
                "mlflow": mlflow.__version__,
            }
        )
        mlflow.log_dict(
            {
                "hashes": hashes,
                "feature_names": validation.feature_names,
                "seed_references": train_references,
                "model_config": asdict(model_config),
                "training_config": asdict(config),
                "relation_fanouts": dict(profile.fanouts),
            },
            "provenance.json",
        )
        result: TrainingResult = fit_hgnn(
            model,
            sampler,
            architecture,
            bundle.views["initial"]["txn"].x,
            bundle.labels,
            train_references,
            validation,
            config,
            output,
            fingerprint=fingerprint,
        )
        for record in result.history:
            step = int(record["epoch"])
            for split in ("train", "validation"):
                for name in (
                    "loss",
                    "average_precision",
                    "roc_auc",
                    "precision",
                    "recall",
                    "f1",
                    "log_loss",
                    "recall_at_1pct_fpr",
                    "fraud_prevalence",
                ):
                    mlflow.log_metric(f"{split}_{name}", record[split][name], step=step)
            mlflow.log_metric(
                "optimization_loss", record["optimization_loss"], step=step
            )
            mlflow.log_metric("learning_rate", record["learning_rate"], step=step)
        mlflow.log_artifact(str(result.best_checkpoint), artifact_path="checkpoint")
        mlflow.log_artifact(str(result.latest_checkpoint), artifact_path="checkpoint")
        mlflow.log_artifact(str(output / "history.json"), artifact_path="history")
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_bytes = peak if sys.platform == "darwin" else peak * 1024
        runtime = time.perf_counter() - began
        mlflow.log_metrics(
            {
                "runtime_seconds": runtime,
                "peak_rss_bytes": peak_bytes,
                "best_validation_ap": result.best_validation_ap,
            }
        )
        summary = {
            "scope": "bounded_training_only_cpu_smoke_with_natural_validation_prefix",
            "feature_variant": "initial",
            "training_seeds": len(train_references),
            "validation_rows": 128,
            "best_epoch": result.best_epoch,
            "best_validation_ap": result.best_validation_ap,
            "history": result.history,
            "runtime_seconds": runtime,
            "peak_rss_bytes": peak_bytes,
            "checkpoint_bytes": result.best_checkpoint.stat().st_size,
            "hashes": hashes,
            "git": git,
            "mlflow_run_id": run.info.run_id,
        }
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary


def main() -> None:
    summary = run_small_cpu_smoke(repository_root(Path.cwd()))
    print(
        json.dumps(
            {
                key: summary[key]
                for key in (
                    "training_seeds",
                    "validation_rows",
                    "best_epoch",
                    "best_validation_ap",
                    "runtime_seconds",
                    "peak_rss_bytes",
                    "checkpoint_bytes",
                )
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
