"""Controlled Phase 5C XGBoost expansion and historical feature ablations."""

from __future__ import annotations

import hashlib
import io
import json
import platform
import resource
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any

import mlflow
import numpy as np

from fraud_detection.features.assembly import AssembledFeatures, ModelFeatureConfig
from fraud_detection.features.preprocessing import PreprocessingPlan
from fraud_detection.models.ablation_data import (
    _expanded_data,
    _verify_baseline,
    load_ablation_specs,
    subset_features,
)
from fraud_detection.models.evaluation import evaluate_binary, save_diagnostic_curves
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


def _peak_rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (1024 * 1024 if platform.system() == "Darwin" else 1024), 2)


def _run_one(
    root: Path,
    name: str,
    train: AssembledFeatures,
    validation: AssembledFeatures,
    labels: tuple[np.ndarray, np.ndarray],
    spec: ModelFeatureConfig,
    plan: PreprocessingPlan,
    schema: dict[str, Any],
    config: XGBoostConfig,
    weighted: bool,
    reference_ap: float,
    reference_run_id: str,
    removed: str | None,
    git_commit: str,
) -> dict[str, Any]:
    matrix_bytes = io.BytesIO()
    train.values.write_ipc(matrix_bytes)
    experiment_schema = {
        "schema_version": 1,
        "status": "experimental_offline",
        "model": "xgboost",
        "configuration": spec.name,
        "feature_names": list(spec.candidates),
        "feature_types": list(train.feature_types),
        "dtypes": [str(dtype) for dtype in train.values.dtypes],
        "rows": train.values.height,
        "training_sha256": schema["training_sha256"],
        "contract_sha256": schema["contract_sha256"],
        "configuration_sha256": schema["configuration_sha256"],
        "source_matrix_sha256": schema["matrix_sha256"],
        "matrix_sha256": hashlib.sha256(matrix_bytes.getvalue()).hexdigest(),
    }
    result = train_xgboost(
        train,
        labels[0],
        spec,
        plan,
        config,
        class_weighted=weighted,
        validation=(validation, labels[1]),
    )
    output = root / "models/xgboost/phase5c" / name
    model_path = output / "model.json"
    save_model(result.booster, model_path)
    restored = load_model(model_path, spec, plan)
    original = predict_proba(result.booster, validation, spec, plan)
    readback = predict_proba(restored, validation, spec, plan)
    if not np.array_equal(original, readback):
        raise XGBoostTrainingError("Phase 5C JSON model readback changed predictions")
    train_metrics = evaluate_binary(
        labels[0], predict_proba(restored, train, spec, plan)
    )
    validation_metrics = evaluate_binary(labels[1], readback)
    plots = save_diagnostic_curves(
        labels[1], readback, result.evaluation_history, output / "plots"
    )
    logged = {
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
        experiment_schema,
        model_path,
        root / "models/xgboost/phase5b/mlflow.db",
        logged,
        git_commit=git_commit,
        experiment=f"phase5c_xgboost_{name}",
    )
    with mlflow.start_run(run_id=run_id):
        mlflow.log_params(
            {
                "feature_configuration": spec.name,
                "feature_names": ",".join(spec.candidates),
                "removed_feature": removed or "none",
                "training_sha256": schema["training_sha256"],
                "validation_sha256": sha256(root / "data/splits/validation.parquet"),
                "best_iteration": result.booster.best_iteration,
                "early_stopping_rounds": config.early_stopping_rounds,
                "classification_threshold": 0.5,
            }
        )
        mlflow.set_tag("reference_run_id", reference_run_id)
        change = validation_metrics["average_precision"] - reference_ap
        mlflow.log_metrics(
            {
                "validation_ap_change": change,
                "validation_ap_relative_change": change / reference_ap,
                "train_validation_ap_gap": train_metrics["average_precision"]
                - validation_metrics["average_precision"],
            }
        )
        mlflow.log_metric("peak_rss_mb", _peak_rss_mb())
        for plot in plots:
            mlflow.log_artifact(str(plot), artifact_path="plots")
    return {
        "feature_names": list(spec.candidates),
        "removed_feature": removed,
        "model_path": str(model_path.relative_to(root)),
        "mlflow_run_id": run_id,
        "scale_pos_weight": result.scale_pos_weight or 1.0,
        "best_iteration": result.booster.best_iteration,
        "training_runtime_seconds": round(result.runtime_seconds, 3),
        "peak_rss_mb": _peak_rss_mb(),
        "train": train_metrics,
        "validation": validation_metrics,
        "train_validation_ap_gap": train_metrics["average_precision"]
        - validation_metrics["average_precision"],
        "reference_validation_ap": reference_ap,
        "reference_run_id": reference_run_id,
        "validation_ap_change": change,
        "validation_ap_relative_change": change / reference_ap,
    }


def run_ablation_experiments(root: Path) -> dict[str, Any]:
    """Compare expanded and two single-feature removals with fixed Phase 5B settings."""
    baseline, expanded_train, expanded_validation, source_schema, plan, configs = (
        _expanded_data(root)
    )
    protocol = load_baseline_protocol(root / "configs/models/xgboost_baseline.yaml")
    initial = load_xgboost_config(root / "configs/models/xgboost.yaml")
    baseline_summary = _verify_baseline(
        root, baseline, plan, configs["xgboost_baseline"]
    )
    ablations = load_ablation_specs(
        root / "configs/models/xgboost_ablation.yaml", configs["xgboost_expanded"], plan
    )
    config = replace(
        initial,
        num_boost_round=protocol.num_boost_round,
        early_stopping_rounds=protocol.early_stopping_rounds,
        params={**initial.params, "eval_metric": "aucpr"},
    )
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    summary: dict[str, Any] = {
        "status": "offline_feature_ablation",
        "training_sha256": baseline.training_sha256,
        "validation_sha256": baseline.validation_sha256,
        "training_rows": len(baseline.train_labels),
        "validation_rows": len(baseline.validation_labels),
        "baseline_mlflow_run_ids": {
            name: item["mlflow_run_id"]
            for name, item in baseline_summary["experiments"].items()
        },
        "baseline_validation_ap": {
            name: item["validation"]["average_precision"]
            for name, item in baseline_summary["experiments"].items()
        },
        "experiments": {},
    }
    labels = (baseline.train_labels, baseline.validation_labels)
    expanded_spec = configs["xgboost_expanded"]
    for name, weighted in (
        ("expanded_unweighted", False),
        ("expanded_class_weighted", True),
    ):
        reference = summary["baseline_validation_ap"][
            "class_weighted" if weighted else "unweighted"
        ]
        summary["experiments"][name] = _run_one(
            root,
            name,
            expanded_train,
            expanded_validation,
            labels,
            expanded_spec,
            plan,
            source_schema,
            config,
            weighted,
            reference,
            baseline_summary["experiments"][
                "class_weighted" if weighted else "unweighted"
            ]["mlflow_run_id"],
            None,
            commit,
        )
    expanded_ap = summary["experiments"]["expanded_unweighted"]["validation"][
        "average_precision"
    ]
    for removed, spec in ablations.items():
        name = f"without_{removed}"
        summary["experiments"][name] = _run_one(
            root,
            name,
            subset_features(expanded_train, expanded_spec, spec),
            subset_features(expanded_validation, expanded_spec, spec),
            labels,
            spec,
            plan,
            source_schema,
            config,
            False,
            expanded_ap,
            summary["experiments"]["expanded_unweighted"]["mlflow_run_id"],
            removed,
            commit,
        )
    target = root / "models/xgboost/phase5c/summary.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


if __name__ == "__main__":
    print(json.dumps(run_ablation_experiments(Path.cwd()), indent=2, sort_keys=True))
