"""Synthetic chronology, calibration, threshold and held-out guard tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from fraud_detection.models.phase9bc_evaluation import chronological_slices, load_config
from fraud_detection.models.phase9bc_heldout import evaluate_heldout
from fraud_detection.models.phase9bc_metrics import (
    apply_calibrator,
    calibration_metrics,
    fit_calibrators,
    operating_points,
)
from fraud_detection.splitting.pipeline import sha256


def test_chronological_slices_preserve_ties() -> None:
    times = np.repeat(np.arange(1, 7), 2)
    parts = chronological_slices(times, 1 / 3, 1 / 3)
    assert [(part.start, part.stop) for part in parts.values()] == [
        (0, 4),
        (4, 8),
        (8, 12),
    ]
    with pytest.raises(ValueError, match="distinct offsets"):
        chronological_slices(np.ones(12), 1 / 3, 1 / 3)


def test_portable_calibration_and_shared_threshold_constraints() -> None:
    raw = np.array([-3, -2, -1, 0, 1, 2, 3, 4], dtype=float)
    probability = 1 / (1 + np.exp(-raw))
    labels = np.array([0, 0, 0, 1, 0, 1, 1, 1], dtype=np.int8)
    fitted = fit_calibrators(raw, probability, labels)
    assert set(fitted) == {"uncalibrated", "platt", "isotonic"}
    for calibrator in fitted.values():
        calibrated = apply_calibrator(calibrator, raw, probability)
        assert calibrated.shape == raw.shape
        assert np.isfinite(calibrated).all()
        assert 0 <= calibrated.min() <= calibrated.max() <= 1
        assert calibration_metrics(labels, calibrated, 5)["brier"] >= 0
    config = {
        "constraints": {
            "max_false_positive_rate": 0.25,
            "max_review_rate": 0.5,
            "min_recall_for_precision": 0.5,
        },
        "hypothetical_costs": {"review_per_alert": 2.0, "missed_fraud": 10.0},
    }
    points = operating_points(labels, probability, config)
    for value in points.values():
        if value["feasible"]:
            assert value["false_positive_rate"] <= 0.25
            assert value["review_rate"] <= 0.5
    selected = points["min_hypothetical_cost"]
    assert selected["feasible"]
    decision = probability >= selected["threshold"]
    assert selected["alerts"] == int(decision.sum())
    assert selected["hypothetical_cost"] == 2 * decision.sum() + 10 * np.sum(
        (labels == 1) & ~decision
    )
    with pytest.raises(ValueError, match="Unknown"):
        apply_calibrator({"method": "unknown"}, raw, probability)


def test_config_and_manual_heldout_evaluation(tmp_path: Path) -> None:
    config = load_config(Path("configs/models/phase9bc_evaluation.yaml"))
    assert config["deployment_intent"] == "E4"
    frozen = {
        "version": 1,
        "status": "intended_candidate_not_promoted",
        "model": "E4",
        "threshold": 0.5,
        "inference": {
            "time_rule": "strictly_earlier_raw_offset",
            "validation_max_offset": 10,
            "ece_bins": 5,
        },
        "calibrator": {"method": "uncalibrated"},
        "model_reference": {"checkpoint_sha256": "checkpoint"},
        "feature_contract": {"preprocessing_manifest_sha256": "preprocessing"},
        "hypothetical_costs": {"review_per_alert": 5.0, "missed_fraud": 100.0},
        "constraints": {"max_false_positive_rate": 0.1, "max_review_rate": 0.5},
        "selection_provenance": {"e4_validation_prediction_sha256": "other"},
    }
    config_path = tmp_path / "frozen.json"
    config_path.write_text(json.dumps(frozen))
    config_path.with_suffix(".sha256").write_text(sha256(config_path) + "\n")
    split = pl.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4],
            "TransactionDT": [11, 12, 12, 13],
            "isFraud": [0, 1, 0, 1],
        }
    )
    heldout_path = tmp_path / "heldout.parquet"
    split.write_parquet(heldout_path)
    predictions = split.with_columns(
        raw_score=pl.Series([-2.0, 2.0, -1.0, 1.0]),
        fraud_probability=pl.Series([0.119, 0.881, 0.269, 0.731]),
    )
    prediction_path = tmp_path / "predictions.parquet"
    predictions.write_parquet(prediction_path)
    provenance_path = tmp_path / "prediction_provenance.json"
    provenance_path.write_text(
        json.dumps(
            {
                "model": "E4",
                "frozen_config_sha256": sha256(config_path),
                "checkpoint_sha256": "checkpoint",
                "preprocessing_manifest_sha256": "preprocessing",
                "time_rule": "strictly_earlier_raw_offset",
                "prediction_sha256": sha256(prediction_path),
            }
        )
    )
    with pytest.raises(ValueError, match="checksum"):
        evaluate_heldout(
            config_path,
            "wrong",
            prediction_path,
            provenance_path,
            heldout_path,
            tmp_path / "output",
            tmp_path / "mlflow.db",
        )
    result = evaluate_heldout(
        config_path,
        sha256(config_path),
        prediction_path,
        provenance_path,
        heldout_path,
        tmp_path / "output",
        tmp_path / "mlflow.db",
    )
    assert result["metrics"]["rows"] == 4
    assert result["metrics"]["confusion_matrix"]["tp"] == 2
    assert (tmp_path / "output/metrics.json").is_file()
