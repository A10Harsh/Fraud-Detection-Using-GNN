"""Data-free checks for chronological baseline policy and binary metrics."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml

from fraud_detection.features.assembly import AssembledFeatures
from fraud_detection.models.evaluation import evaluate_binary, save_diagnostic_curves
from fraud_detection.models.training import (
    aligned_labels,
    load_baseline_protocol,
    verify_split_manifest,
)
from fraud_detection.models.xgboost import XGBoostTrainingError

ROOT = Path(__file__).resolve().parents[1]


def test_protocol_is_fixed_and_requires_aucpr(tmp_path: Path) -> None:
    """Keep the Phase 5B threshold descriptive and stopping metric explicit."""
    protocol = load_baseline_protocol(ROOT / "configs/models/xgboost_baseline.yaml")
    assert protocol.threshold == 0.5
    assert protocol.recall_fpr_limit == 0.01
    raw = yaml.safe_load((ROOT / "configs/models/xgboost_baseline.yaml").read_text())
    raw["early_stopping_metric"] = "logloss"
    path = tmp_path / "changed.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(XGBoostTrainingError, match="AUCPR"):
        load_baseline_protocol(path)


def test_label_order_and_temporal_manifest_controls() -> None:
    """Reject reordered labels and validation that overlaps training time."""
    features = AssembledFeatures(
        pl.Series("TransactionID", [10, 11, 12, 13]),
        pl.DataFrame({"amount_raw": [1.0, 2.0, 3.0, 4.0]}),
        ("q",),
        pl.DataFrame({"state": [0, 0, 0, 0]}),
    )
    labels = pl.DataFrame({"TransactionID": [10, 11, 12, 13], "isFraud": [0, 1, 0, 1]})
    np.testing.assert_array_equal(aligned_labels(features, labels, 4), [0, 1, 0, 1])
    with pytest.raises(XGBoostTrainingError, match="aligned"):
        aligned_labels(features, labels.reverse(), 4)
    manifest = {
        "splits": {
            "train": {"sha256": "a", "transaction_count": 4, "max_transaction_dt": 7},
            "validation": {
                "sha256": "b",
                "transaction_count": 2,
                "min_transaction_dt": 8,
            },
        }
    }
    verify_split_manifest(manifest, "a", "b", 4, 2)
    changed = deepcopy(manifest)
    changed["splits"]["validation"]["min_transaction_dt"] = 7
    with pytest.raises(XGBoostTrainingError, match="boundary"):
        verify_split_manifest(changed, "a", "b", 4, 2)
    with pytest.raises(XGBoostTrainingError, match="hash"):
        verify_split_manifest(manifest, "a", "wrong", 4, 2)


def test_binary_metrics_and_curves(tmp_path: Path) -> None:
    """Distinguish ranking metrics from the fixed 0.5 confusion matrix."""
    labels = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.6, 0.4, 0.9])
    metrics = evaluate_binary(labels, probabilities)
    assert metrics["confusion_matrix"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["false_positive_rate"] == 0.5
    assert metrics["accuracy"] == 0.5
    assert metrics["average_precision"] == pytest.approx(0.8333333333333333)
    assert metrics["recall_at_1pct_fpr"] == 0.5
    history = {"train": {"aucpr": [0.4, 0.6]}, "validation": {"aucpr": [0.3, 0.5]}}
    plots = save_diagnostic_curves(labels, probabilities, history, tmp_path)
    assert {path.name for path in plots} == {
        "roc.png",
        "precision_recall.png",
        "learning_aucpr.png",
    }
    assert all(path.stat().st_size > 0 for path in plots)
    with pytest.raises(ValueError, match="aligned binary labels"):
        evaluate_binary(labels, probabilities[:2])
