"""Deterministic DVC stages for the fixed experimental XGBoost benchmark."""

from __future__ import annotations

import argparse
import json
import platform
import resource
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any

import dvc
import mlflow
import numpy as np
import optuna
import polars as pl
import sklearn
import yaml

from fraud_detection.models.benchmark_data import (
    OUTPUT,
    benchmark_configuration,
    load_benchmark_data,
    write_validation_features,
)
from fraud_detection.models.evaluation import evaluate_binary
from fraud_detection.models.training import load_baseline_protocol
from fraud_detection.models.xgboost import (
    XGBoostConfig,
    XGBoostTrainingError,
    load_model,
    load_xgboost_config,
    log_training_run,
    predict_proba,
    save_model,
    train_xgboost,
)
from fraud_detection.splitting.pipeline import sha256


def benchmark_training_config(root: Path) -> XGBoostConfig:
    """Use the unchanged Phase 5C seed, CPU parameters and stopping protocol."""
    protocol = load_baseline_protocol(root / "configs/models/xgboost_baseline.yaml")
    initial = load_xgboost_config(root / "configs/models/xgboost.yaml")
    if protocol.threshold != 0.5 or initial.seed != 42:
        raise XGBoostTrainingError("Fixed benchmark seed or threshold changed")
    return replace(
        initial,
        num_boost_round=protocol.num_boost_round,
        early_stopping_rounds=protocol.early_stopping_rounds,
        params={**initial.params, "eval_metric": "aucpr"},
    )


def _git_provenance(root: Path) -> tuple[str, str]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return commit, "dirty" if status else "clean"


def _peak_rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (1024 * 1024 if platform.system() == "Darwin" else 1024), 2)


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def train_benchmark(root: Path) -> dict[str, Any]:
    """Fit the fixed ten-feature model; keep volatile MLflow evidence outside DVC."""
    data, plan, spec = load_benchmark_data(root)
    config = benchmark_training_config(root)
    result = train_xgboost(
        data.train,
        data.train_labels,
        spec,
        plan,
        config,
        validation=(data.validation, data.validation_labels),
    )
    output = root / OUTPUT
    model_path = output / "model.json"
    save_model(result.booster, model_path)
    restored = load_model(model_path, spec, plan)
    train_probabilities = predict_proba(restored, data.train, spec, plan)
    valid_probabilities = predict_proba(restored, data.validation, spec, plan)
    if not np.array_equal(
        valid_probabilities,
        predict_proba(result.booster, data.validation, spec, plan),
    ):
        raise XGBoostTrainingError("Serialized benchmark predictions changed")
    metrics = {
        "train": evaluate_binary(data.train_labels, train_probabilities),
        "validation": evaluate_binary(data.validation_labels, valid_probabilities),
    }
    record = {
        "version": 1,
        "status": "offline_experimental_benchmark",
        "configuration": spec.name,
        "training_sha256": data.training_sha256,
        "validation_sha256": data.validation_sha256,
        "training_feature_sha256": data.schema["matrix_sha256"],
        "validation_feature_sha256": sha256(output / "validation_features.parquet"),
        "model_sha256": sha256(model_path),
        "feature_names": list(spec.candidates),
        "feature_types": list(data.train.feature_types),
        "feature_dtypes": [str(dtype) for dtype in data.train.values.dtypes],
        "config_sha256": sha256(root / "configs/models/xgboost_benchmark.yaml"),
        "seed": config.seed,
        "parameters": config.params,
        "num_boost_round": config.num_boost_round,
        "early_stopping_rounds": config.early_stopping_rounds,
        "best_iteration": result.booster.best_iteration,
        "model_tree_count": result.booster.num_boosted_rounds(),
    }
    _write_json(output / "training_record.json", record)
    commit, worktree = _git_provenance(root)
    logged = {
        f"{split}_{key}": value
        for split, values in metrics.items()
        for key, value in values.items()
        if isinstance(value, (int, float))
    }
    run_id = log_training_run(
        result,
        config,
        data.schema,
        model_path,
        root / "models/xgboost/phase5b/mlflow.db",
        logged,
        git_commit=commit,
        experiment="phase5f_xgboost_dvc_benchmark",
    )
    with mlflow.start_run(run_id=run_id):
        mlflow.log_params(
            {
                "benchmark_configuration": spec.name,
                "training_sha256": data.training_sha256,
                "validation_sha256": data.validation_sha256,
                "training_feature_sha256": record["training_feature_sha256"],
                "validation_feature_sha256": record["validation_feature_sha256"],
                "benchmark_config_sha256": record["config_sha256"],
                "uv_lock_sha256": sha256(root / "uv.lock"),
                "best_iteration": result.booster.best_iteration,
                "classification_threshold": 0.5,
            }
        )
        mlflow.set_tags(
            {
                "working_tree_status": worktree,
                "numpy": np.__version__,
                "polars": pl.__version__,
                "scikit_learn": sklearn.__version__,
                "optuna": optuna.__version__,
                "dvc": dvc.__version__,
                "pyyaml": yaml.__version__,
                "feature_names": ",".join(spec.candidates),
                "feature_types": ",".join(data.train.feature_types),
                "benchmark_status": "offline_experimental",
            }
        )
        mlflow.log_metric("peak_rss_mb", _peak_rss_mb())
        mlflow.log_dict(metrics, "benchmark_metrics.json")
        mlflow.log_artifact(
            str(root / "configs/models/xgboost_benchmark.yaml"),
            artifact_path="configuration",
        )
    _write_json(
        root / "models/xgboost/phase5f/latest_run.json",
        {
            "mlflow_run_id": run_id,
            "training_runtime_seconds": result.runtime_seconds,
            "peak_rss_mb": _peak_rss_mb(),
            "git_commit": commit,
            "working_tree_status": worktree,
        },
    )
    return record


def evaluate_benchmark(root: Path) -> dict[str, Any]:
    """Recompute fixed metrics and deterministic provenance from serialized model."""
    data, plan, spec = load_benchmark_data(root)
    _, _, benchmark = benchmark_configuration(root)
    output = root / OUTPUT
    model_path = output / "model.json"
    record = json.loads((output / "training_record.json").read_text())
    expected = {
        "training_sha256": data.training_sha256,
        "validation_sha256": data.validation_sha256,
        "training_feature_sha256": data.schema["matrix_sha256"],
        "validation_feature_sha256": sha256(output / "validation_features.parquet"),
        "model_sha256": sha256(model_path),
        "feature_names": list(spec.candidates),
        "feature_types": list(data.train.feature_types),
        "feature_dtypes": [str(dtype) for dtype in data.train.values.dtypes],
        "config_sha256": sha256(root / "configs/models/xgboost_benchmark.yaml"),
    }
    if record.get("status") != "offline_experimental_benchmark" or any(
        record.get(key) != value for key, value in expected.items()
    ):
        raise XGBoostTrainingError("Benchmark training record lineage changed")
    model = load_model(model_path, spec, plan)
    if model.best_iteration != record["best_iteration"]:
        raise XGBoostTrainingError("Benchmark best iteration changed")
    metrics = {
        "train": evaluate_binary(
            data.train_labels, predict_proba(model, data.train, spec, plan)
        ),
        "validation": evaluate_binary(
            data.validation_labels, predict_proba(model, data.validation, spec, plan)
        ),
    }
    if (
        abs(
            metrics["validation"]["average_precision"]
            - benchmark["reference_validation_ap"]
        )
        > 1e-8
    ):
        raise XGBoostTrainingError("Reproduced benchmark differs from Phase 5C AP")
    _write_json(output / "metrics.json", metrics)
    manifest = {
        "version": 1,
        "status": "offline_experimental_benchmark",
        "model_path": str(model_path.relative_to(root)),
        "model_sha256": record["model_sha256"],
        "training_record_sha256": sha256(output / "training_record.json"),
        "metrics_sha256": sha256(output / "metrics.json"),
        "training_sha256": data.training_sha256,
        "validation_sha256": data.validation_sha256,
        "training_feature_sha256": record["training_feature_sha256"],
        "validation_feature_sha256": record["validation_feature_sha256"],
        "fitted_numerical_sha256": sha256(
            root / "artifacts/feature_engineering/numerical/xgboost_fitted.json"
        ),
        "fitted_categorical_sha256": sha256(
            root / "artifacts/feature_engineering/categorical/fitted_categories.json"
        ),
        "historical_features_sha256": sha256(
            root
            / "artifacts/feature_engineering/historical/historical_features.parquet"
        ),
        "feature_names": list(spec.candidates),
        "feature_types": list(data.train.feature_types),
        "feature_dtypes": [str(dtype) for dtype in data.train.values.dtypes],
        "seed": record["seed"],
        "best_iteration": record["best_iteration"],
        "prediction_rounds": record["best_iteration"] + 1,
        "reference_run_id": benchmark["reference_run_id"],
        "reference_validation_ap": benchmark["reference_validation_ap"],
        "threshold": 0.5,
        "uv_lock_sha256": sha256(root / "uv.lock"),
    }
    _write_json(output / "manifest.json", manifest)
    verify_benchmark_manifest(root)
    return metrics


def verify_benchmark_manifest(root: Path) -> dict[str, Any]:
    """Check deterministic model, metrics and training-record links before reuse."""
    output = root / OUTPUT
    manifest = json.loads((output / "manifest.json").read_text())
    record = json.loads((output / "training_record.json").read_text())
    expected = {
        "model_sha256": sha256(output / "model.json"),
        "training_record_sha256": sha256(output / "training_record.json"),
        "metrics_sha256": sha256(output / "metrics.json"),
        "feature_names": record["feature_names"],
        "feature_types": record["feature_types"],
        "feature_dtypes": record["feature_dtypes"],
        "training_sha256": record["training_sha256"],
        "validation_sha256": record["validation_sha256"],
    }
    if (
        manifest.get("status") != "offline_experimental_benchmark"
        or manifest.get("model_path") != str(OUTPUT / "model.json")
        or any(manifest.get(key) != value for key, value in expected.items())
    ):
        raise XGBoostTrainingError("Benchmark manifest checksum or schema changed")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Fixed XGBoost DVC benchmark stages")
    parser.add_argument("stage", choices=("validation", "train", "evaluate"))
    args = parser.parse_args()
    root = Path.cwd()
    if args.stage == "validation":
        result = write_validation_features(root)
    elif args.stage == "train":
        result = train_benchmark(root)
    else:
        result = evaluate_benchmark(root)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
