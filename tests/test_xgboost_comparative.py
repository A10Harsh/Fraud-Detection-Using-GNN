"""Data-free checks for Phase 5E comparison and artifact contracts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fraud_detection.models.comparative_artifacts import (
    _check_metrics,
    validate_manifest,
)
from fraud_detection.models.evaluation import evaluate_binary
from fraud_detection.models.temporal_evaluation import chronological_windows
from fraud_detection.models.xgboost import XGBoostTrainingError
from fraud_detection.splitting.pipeline import sha256


def test_chronological_windows_preserve_complete_offset_groups() -> None:
    offsets = np.repeat(np.arange(12), [2, 3, 1, 2, 4, 1, 2, 3, 2, 4, 1, 3])
    windows = chronological_windows(offsets)
    assert len(windows) == 4
    assert windows[0][0] == 0 and windows[-1][1] == len(offsets)
    assert all(offsets[end - 1] < offsets[end] for _, end in windows[:-1])
    assert (
        max(end - start for start, end in windows)
        - min(end - start for start, end in windows)
        <= 4
    )
    with pytest.raises(XGBoostTrainingError, match="sorted"):
        chronological_windows(np.array([2, 1] * 12))
    with pytest.raises(XGBoostTrainingError, match="nonempty"):
        chronological_windows(np.zeros(20, dtype=int))


def test_saved_metric_comparison_rejects_changed_values() -> None:
    actual = evaluate_binary(
        np.array([0, 1, 0, 1, 0, 1]),
        np.array([0.1, 0.8, 0.2, 0.3, 0.4, 0.9]),
    )
    _check_metrics(actual, actual.copy())
    changed = {**actual, "average_precision": actual["average_precision"] - 0.01}
    with pytest.raises(XGBoostTrainingError, match="average_precision"):
        _check_metrics(changed, actual)
    changed = {**actual, "confusion_matrix": {**actual["confusion_matrix"], "tp": 0}}
    with pytest.raises(XGBoostTrainingError, match="confusion"):
        _check_metrics(changed, actual)


def test_manifest_rejects_checksum_and_schema_changes(tmp_path: Path) -> None:
    path = tmp_path / "models/xgboost/candidate/model.json"
    path.parent.mkdir(parents=True)
    path.write_text("model")
    manifest = {
        "model_id": "candidate",
        "mlflow_run_id": "run",
        "mlflow_artifact_uri": "file:///tmp/run",
        "model_path": str(path.relative_to(tmp_path)),
        "model_sha256": sha256(path),
        "feature_names": ["amount_raw"],
        "feature_types": ["q"],
        "feature_dtypes": ["Float64"],
        "training_sha256": "a" * 64,
        "validation_sha256": "b" * 64,
        "seed": 42,
        "hyperparameters": {},
        "boosting_rounds": 5,
        "prediction_rounds": 5,
        "best_iteration": None,
        "evaluation": {"validation": {"average_precision": 0.4}},
        "preprocessing_artifacts": [],
        "versions": {},
        "git_commit": "not_recorded",
        "limitations": [],
    }
    validate_manifest(manifest, tmp_path)
    with pytest.raises(XGBoostTrainingError, match="schema"):
        validate_manifest(
            {**manifest, "feature_names": ["amount_raw", "amount_raw"]}, tmp_path
        )
    path.write_text("changed")
    with pytest.raises(XGBoostTrainingError, match="checksum"):
        validate_manifest(manifest, tmp_path)


def test_candidate_summaries_require_same_frozen_splits(tmp_path: Path) -> None:
    import json

    from fraud_detection.models.comparative_artifacts import _summary_candidates

    train = tmp_path / "data/splits/train.parquet"
    valid = tmp_path / "data/splits/validation.parquet"
    train.parent.mkdir(parents=True)
    train.write_bytes(b"train")
    valid.write_bytes(b"validation")
    common = {"training_sha256": sha256(train), "validation_sha256": sha256(valid)}
    summaries = {
        "phase5b/summary.json": {
            **common,
            "threshold": 0.5,
            "feature_names": ["a"],
            "experiments": {"unweighted": {"model_path": "a"}},
        },
        "phase5c/summary.json": {
            **common,
            "experiments": {"expanded_unweighted": {"feature_names": ["a", "b"]}},
        },
        "phase5d/selected_summary.json": common,
        "phase5d/summary.json": {"total_runtime_seconds": 10.0, "peak_rss_mb": 100.0},
        "regularized_challenger/summary.json": common,
    }
    for name, content in summaries.items():
        path = tmp_path / "models/xgboost" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(content))
    candidates, training_hash, validation_hash = _summary_candidates(tmp_path)
    assert len(candidates) == 4
    assert (training_hash, validation_hash) == (sha256(train), sha256(valid))
    summaries["phase5c/summary.json"]["validation_sha256"] = "0" * 64
    (tmp_path / "models/xgboost/phase5c/summary.json").write_text(
        json.dumps(summaries["phase5c/summary.json"])
    )
    with pytest.raises(XGBoostTrainingError, match="incomparable"):
        _summary_candidates(tmp_path)


def test_temporal_metrics_use_each_window_prevalence(tmp_path: Path) -> None:
    import polars as pl

    from fraud_detection.models.temporal_evaluation import _temporal_report

    labels = np.array([0, 1] * 8)
    probabilities = np.array([0.1, 0.9] * 8)
    path = tmp_path / "data/splits/validation.parquet"
    path.parent.mkdir(parents=True)
    pl.DataFrame(
        {
            "TransactionID": list(range(16)),
            "TransactionDT": np.repeat(np.arange(8), 2),
            "isFraud": labels,
            "identity_available": [False] * 16,
        }
    ).write_parquet(path)
    result = _temporal_report(tmp_path, labels, {"frozen": probabilities})
    assert len(result["windows"]) == 4
    assert all(
        window["models"]["frozen"]["ap_lift_over_prevalence"] == 2.0
        for window in result["windows"]
    )
    assert result["population_std"]["frozen"]["average_precision"] == 0
