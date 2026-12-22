"""Frozen XGBoost summary comparability and retained artifact schema checks."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from fraud_detection.models.xgboost import XGBoostTrainingError
from fraud_detection.splitting.pipeline import sha256

METRICS = (
    "average_precision",
    "roc_auc",
    "precision",
    "recall",
    "f1",
    "false_positive_rate",
    "recall_at_1pct_fpr",
    "log_loss",
)


def validate_manifest(manifest: dict[str, Any], root: Path) -> None:
    """Reject stale or incomplete retained-model manifests before future reuse."""
    required = {
        "model_id",
        "mlflow_run_id",
        "mlflow_artifact_uri",
        "model_path",
        "model_sha256",
        "feature_names",
        "feature_types",
        "feature_dtypes",
        "training_sha256",
        "validation_sha256",
        "seed",
        "hyperparameters",
        "boosting_rounds",
        "prediction_rounds",
        "best_iteration",
        "evaluation",
        "preprocessing_artifacts",
        "versions",
        "git_commit",
        "limitations",
    }
    if (
        set(manifest) != required
        or not manifest["model_id"]
        or not manifest["mlflow_run_id"]
    ):
        raise XGBoostTrainingError("Model manifest fields are missing or unexpected")
    names = manifest["feature_names"]
    if (
        not names
        or len(names) != len(set(names))
        or len(names) != len(manifest["feature_types"])
        or len(names) != len(manifest["feature_dtypes"])
    ):
        raise XGBoostTrainingError("Model manifest feature schema is invalid")
    path = root / manifest["model_path"]
    if (
        not path.is_file()
        or not path.is_relative_to(root / "models/xgboost")
        or sha256(path) != manifest["model_sha256"]
    ):
        raise XGBoostTrainingError("Model artifact checksum or path changed")
    if (
        manifest["boosting_rounds"] <= 0
        or not 0 < manifest["prediction_rounds"] <= manifest["boosting_rounds"]
        or manifest["seed"] != 42
        or manifest["evaluation"]["validation"]["average_precision"] < 0
    ):
        raise XGBoostTrainingError(
            "Model manifest training or evaluation contract changed"
        )
    for artifact in manifest["preprocessing_artifacts"]:
        if (
            not isinstance(artifact, dict)
            or set(artifact) != {"path", "sha256"}
            or not (root / artifact["path"]).is_file()
            or sha256(root / artifact["path"]) != artifact["sha256"]
        ):
            raise XGBoostTrainingError("Preprocessing artifact checksum changed")


def _summary_candidates(root: Path) -> tuple[list[dict[str, Any]], str, str]:
    baseline = json.loads((root / "models/xgboost/phase5b/summary.json").read_text())
    expanded = json.loads((root / "models/xgboost/phase5c/summary.json").read_text())
    optimized = json.loads(
        (root / "models/xgboost/phase5d/selected_summary.json").read_text()
    )
    study_summary = json.loads(
        (root / "models/xgboost/phase5d/summary.json").read_text()
    )
    challenger = json.loads(
        (root / "models/xgboost/regularized_challenger/summary.json").read_text()
    )
    train_hash, valid_hash = baseline["training_sha256"], baseline["validation_sha256"]
    if any(
        item["training_sha256"] != train_hash or item["validation_sha256"] != valid_hash
        for item in (expanded, optimized, challenger)
    ):
        raise XGBoostTrainingError("Candidate dataset hashes are incomparable")
    if (
        sha256(root / "data/splits/train.parquet") != train_hash
        or sha256(root / "data/splits/validation.parquet") != valid_hash
    ):
        raise XGBoostTrainingError("Chronological dataset hashes changed")
    if baseline["threshold"] != 0.5:
        raise XGBoostTrainingError("Phase 5B classification threshold changed")
    rows = [
        {
            "model_id": f"phase5b_{name}",
            **record,
            "feature_names": baseline["feature_names"],
        }
        for name, record in baseline["experiments"].items()
    ]
    rows += [
        {"model_id": f"phase5c_{name}", **record}
        for name, record in expanded["experiments"].items()
    ]
    rows.append(
        {
            "model_id": "phase5d_optimized",
            **optimized,
            "feature_names": expanded["experiments"]["expanded_unweighted"][
                "feature_names"
            ],
            "best_iteration": None,
            "optimization_runtime_seconds": study_summary["total_runtime_seconds"],
            "optimization_peak_rss_mb": study_summary["peak_rss_mb"],
        }
    )
    rows.append(
        {
            "model_id": "regularized_challenger",
            **challenger,
            "feature_names": baseline["feature_names"],
        }
    )
    return rows, train_hash, valid_hash


def _check_metrics(recorded: dict[str, Any], actual: dict[str, Any]) -> None:
    for key in METRICS:
        if not math.isclose(recorded[key], actual[key], rel_tol=0, abs_tol=1e-10):
            raise XGBoostTrainingError(
                f"Saved {key} differs from frozen model predictions"
            )
    if recorded["confusion_matrix"] != actual["confusion_matrix"]:
        raise XGBoostTrainingError("Saved confusion matrix differs from predictions")
