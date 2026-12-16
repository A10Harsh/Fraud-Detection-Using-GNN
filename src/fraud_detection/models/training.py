"""Chronological eight-feature XGBoost baseline experiments on verified artifacts."""

from __future__ import annotations

import hashlib
import json
import platform
import resource
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import polars as pl

from fraud_detection.eda.access import scan_validation
from fraud_detection.features.assembly import (
    AssembledFeatures,
    assemble_model_features,
    config_digest,
    load_model_feature_config,
)
from fraud_detection.features.categorical import load_fitted_categorical
from fraud_detection.features.contracts import load_contract, read_unique_yaml
from fraud_detection.features.historical import _digest, load_historical_config
from fraud_detection.features.inventory import training_source
from fraud_detection.features.numerical import load_fitted_numerical
from fraud_detection.features.preprocessing import load_preprocessing_plan
from fraud_detection.models.evaluation import evaluate_binary, save_diagnostic_curves
from fraud_detection.models.xgboost import (
    XGBoostTrainingError,
    load_feature_artifact,
    load_model,
    load_xgboost_config,
    log_training_run,
    predict_proba,
    save_model,
    train_xgboost,
)
from fraud_detection.splitting.pipeline import sha256


@dataclass(frozen=True)
class BaselineProtocol:
    """Fixed Phase 5B stopping and diagnostic settings, without tuning."""

    num_boost_round: int
    early_stopping_rounds: int
    threshold: float
    recall_fpr_limit: float


@dataclass(frozen=True)
class BaselineData:
    """Aligned chronological matrices, labels and verified lineage."""

    train: AssembledFeatures
    train_labels: np.ndarray
    validation: AssembledFeatures
    validation_labels: np.ndarray
    schema: dict[str, Any]
    training_sha256: str
    validation_sha256: str


def load_baseline_protocol(path: Path) -> BaselineProtocol:
    """Read the fixed comparison design; reject threshold or metric changes."""
    raw = read_unique_yaml(path)
    if (
        not isinstance(raw, dict)
        or set(raw)
        != {
            "version",
            "status",
            "num_boost_round",
            "early_stopping_rounds",
            "early_stopping_metric",
            "classification_threshold",
            "recall_fpr_limit",
        }
        or raw["version"] != 1
        or raw["status"] != "baseline_experiment"
    ):
        raise XGBoostTrainingError("Phase 5B protocol schema or status changed")
    if (
        raw["early_stopping_metric"] != "aucpr"
        or raw["classification_threshold"] != 0.5
        or raw["recall_fpr_limit"] != 0.01
    ):
        raise XGBoostTrainingError(
            "Phase 5B AUCPR and fixed diagnostic thresholds changed"
        )
    if (
        type(raw["num_boost_round"]) is not int
        or type(raw["early_stopping_rounds"]) is not int
        or raw["num_boost_round"] <= raw["early_stopping_rounds"]
        or raw["early_stopping_rounds"] <= 0
    ):
        raise XGBoostTrainingError("Phase 5B boosting/stopping rounds are invalid")
    return BaselineProtocol(
        raw["num_boost_round"], raw["early_stopping_rounds"], 0.5, 0.01
    )


def aligned_labels(
    features: AssembledFeatures, label_frame: pl.DataFrame, expected_rows: int
) -> np.ndarray:
    """Reject label joins or reorderings that differ from artifact TransactionIDs."""
    if (
        label_frame.columns != ["TransactionID", "isFraud"]
        or label_frame.height != expected_rows
        or features.values.height != expected_rows
        or not label_frame["TransactionID"].equals(features.transaction_ids)
        or label_frame["isFraud"].null_count()
        or not set(label_frame["isFraud"].unique().to_list()) == {0, 1}
    ):
        raise XGBoostTrainingError("Labels and feature TransactionIDs are not aligned")
    return label_frame["isFraud"].to_numpy().astype(np.int32)


def verify_split_manifest(
    manifest: dict[str, Any],
    train_hash: str,
    validation_hash: str,
    train_rows: int,
    validation_rows: int,
) -> None:
    """Require the immutable train split and later natural validation period."""
    try:
        train = manifest["splits"]["train"]
        validation = manifest["splits"]["validation"]
        valid = (
            train["sha256"] == train_hash
            and validation["sha256"] == validation_hash
            and train["transaction_count"] == train_rows
            and validation["transaction_count"] == validation_rows
            and train["max_transaction_dt"] < validation["min_transaction_dt"]
        )
    except (KeyError, TypeError):
        valid = False
    if not valid:
        raise XGBoostTrainingError(
            "Chronological split hash, rows or time boundary changed"
        )


def load_baseline_data(root: Path) -> BaselineData:
    """Load only train and validation with frozen train-fitted transforms."""
    train_source, manifest, train_hash = training_source(root)
    contract_path = root / "configs/features/feature_contract.yaml"
    contract_hash = hashlib.sha256(contract_path.read_bytes()).hexdigest()
    plan = load_preprocessing_plan(
        root / "configs/features/preprocessing.yaml", load_contract(contract_path)
    )
    configurations = load_model_feature_config(
        root / "configs/features/model_features.yaml", plan
    )
    spec = configurations["xgboost_baseline"]
    if any(plan.candidates[name].kind == "historical" for name in spec.candidates):
        raise XGBoostTrainingError("Eight-feature baseline cannot use history")
    train_features, schema = load_feature_artifact(
        root / "artifacts/feature_engineering/model_features",
        spec,
        plan,
        expected_training_sha256=train_hash,
        expected_contract_sha256=contract_hash,
        expected_configuration_sha256=config_digest(configurations),
    )
    train_labels = aligned_labels(
        train_features,
        train_source.select("TransactionID", "isFraud").collect(),
        manifest["splits"]["train"]["transaction_count"],
    )
    numerical = load_fitted_numerical(
        root / "artifacts/feature_engineering/numerical/xgboost_fitted.json",
        plan,
        expected_train_sha256=train_hash,
        expected_contract_sha256=contract_hash,
    )
    categorical = load_fitted_categorical(
        root / "artifacts/feature_engineering/categorical/fitted_categories.json",
        plan,
        expected_train_sha256=train_hash,
        expected_contract_sha256=contract_hash,
    )
    historical_path = (
        root / "artifacts/feature_engineering/historical/historical_features.parquet"
    )
    historical_report = json.loads(
        (historical_path.parent / "historical_metrics.json").read_text()
    )
    historical_config = load_historical_config(
        root / "configs/features/historical.yaml", plan, load_contract(contract_path)
    )
    if (
        historical_report["training_sha256"] != train_hash
        or historical_report["artifact_sha256"] != sha256(historical_path)
        or historical_report["config_sha256"] != _digest(historical_config)
    ):
        raise XGBoostTrainingError("Historical training artifact provenance changed")
    validation_path = root / "data/splits/validation.parquet"
    validation_hash = sha256(validation_path)
    selected = [
        "TransactionID",
        *sorted(set(numerical.source_columns) | set(categorical.source_columns)),
    ]
    validation_source = scan_validation(validation_path)
    validation_frame = validation_source.select(*selected, "isFraud").collect()
    verify_split_manifest(
        manifest,
        train_hash,
        validation_hash,
        len(train_labels),
        validation_frame.height,
    )
    validation_features = assemble_model_features(
        validation_frame.select(selected),
        pl.DataFrame(),
        plan,
        numerical,
        categorical,
        spec,
    )
    validation_labels = aligned_labels(
        validation_features,
        validation_frame.select("TransactionID", "isFraud"),
        manifest["splits"]["validation"]["transaction_count"],
    )
    return BaselineData(
        train_features,
        train_labels,
        validation_features,
        validation_labels,
        schema,
        train_hash,
        validation_hash,
    )


def _peak_rss_mb() -> float:
    """Normalize process high-water RSS units on macOS and Linux."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (1024 * 1024 if platform.system() == "Darwin" else 1024), 2)


def run_baseline_experiments(root: Path) -> dict[str, Any]:
    """Run only unweighted and weighted eight-feature chronological baselines."""
    data = load_baseline_data(root)
    protocol = load_baseline_protocol(root / "configs/models/xgboost_baseline.yaml")
    initial = load_xgboost_config(root / "configs/models/xgboost.yaml")
    config = replace(
        initial,
        num_boost_round=protocol.num_boost_round,
        early_stopping_rounds=protocol.early_stopping_rounds,
        params={**initial.params, "eval_metric": "aucpr"},
    )
    definitions = load_contract(root / "configs/features/feature_contract.yaml")
    plan = load_preprocessing_plan(
        root / "configs/features/preprocessing.yaml", definitions
    )
    spec = load_model_feature_config(
        root / "configs/features/model_features.yaml", plan
    )["xgboost_baseline"]
    output_dir = root / "models/xgboost/phase5b"
    output_dir.mkdir(parents=True, exist_ok=True)
    tracking_db = output_dir / "mlflow.db"
    git_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    summary: dict[str, Any] = {
        "status": "offline_baseline_experiment",
        "configuration": spec.name,
        "feature_names": list(spec.candidates),
        "training_sha256": data.training_sha256,
        "validation_sha256": data.validation_sha256,
        "training_rows": len(data.train_labels),
        "training_fraud_count": int(data.train_labels.sum()),
        "validation_rows": len(data.validation_labels),
        "validation_fraud_count": int(data.validation_labels.sum()),
        "validation_no_skill_ap": float(data.validation_labels.mean()),
        "threshold": protocol.threshold,
        "early_stopping_metric": "xgboost_native_aucpr",
        "experiments": {},
    }
    for name, weighted in (("unweighted", False), ("class_weighted", True)):
        result = train_xgboost(
            data.train,
            data.train_labels,
            spec,
            plan,
            config,
            class_weighted=weighted,
            validation=(data.validation, data.validation_labels),
        )
        model_path = output_dir / name / "model.json"
        save_model(result.booster, model_path)
        restored = load_model(model_path, spec, plan)
        train_probabilities = predict_proba(result.booster, data.train, spec, plan)
        validation_probabilities = predict_proba(
            result.booster, data.validation, spec, plan
        )
        if not np.array_equal(
            validation_probabilities,
            predict_proba(restored, data.validation, spec, plan),
        ):
            raise XGBoostTrainingError(
                "Best-iteration predictions changed after JSON readback"
            )
        train_metrics = evaluate_binary(
            data.train_labels,
            train_probabilities,
            threshold=protocol.threshold,
            recall_fpr_limit=protocol.recall_fpr_limit,
        )
        validation_metrics = evaluate_binary(
            data.validation_labels,
            validation_probabilities,
            threshold=protocol.threshold,
            recall_fpr_limit=protocol.recall_fpr_limit,
        )
        plots = save_diagnostic_curves(
            data.validation_labels,
            validation_probabilities,
            result.evaluation_history,
            output_dir / name / "plots",
        )
        peak_rss_mb = _peak_rss_mb()
        logged_metrics = {
            f"{split}_{key}": value
            for split, metrics in (
                ("train", train_metrics),
                ("validation", validation_metrics),
            )
            for key, value in metrics.items()
            if isinstance(value, (int, float))
        }
        run_id = log_training_run(
            result,
            config,
            data.schema,
            model_path,
            tracking_db,
            logged_metrics,
            git_commit=git_commit,
            experiment=f"phase5b_xgboost_{name}",
        )
        with mlflow.start_run(run_id=run_id):
            mlflow.log_params(
                {
                    "best_iteration": result.booster.best_iteration,
                    "best_native_aucpr": result.booster.best_score,
                    "early_stopping_rounds": protocol.early_stopping_rounds,
                    "classification_threshold": protocol.threshold,
                    "training_sha256": data.training_sha256,
                    "validation_sha256": data.validation_sha256,
                    "feature_matrix_sha256": data.schema["matrix_sha256"],
                }
            )
            mlflow.log_metric("peak_rss_mb", peak_rss_mb)
            for path in plots:
                mlflow.log_artifact(str(path), artifact_path="plots")
        summary["experiments"][name] = {
            "mlflow_experiment": f"phase5b_xgboost_{name}",
            "mlflow_run_id": run_id,
            "model_path": str(model_path.relative_to(root)),
            "plot_paths": [str(path.relative_to(root)) for path in plots],
            "scale_pos_weight": result.scale_pos_weight or 1.0,
            "best_iteration": result.booster.best_iteration,
            "best_native_aucpr": float(result.booster.best_score),
            "training_runtime_seconds": round(result.runtime_seconds, 3),
            "peak_rss_mb": peak_rss_mb,
            "train": train_metrics,
            "validation": validation_metrics,
            "train_validation_ap_gap": train_metrics["average_precision"]
            - validation_metrics["average_precision"],
            "train_validation_roc_auc_gap": train_metrics["roc_auc"]
            - validation_metrics["roc_auc"],
        }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    return summary


if __name__ == "__main__":
    print(json.dumps(run_baseline_experiments(Path.cwd()), indent=2, sort_keys=True))
