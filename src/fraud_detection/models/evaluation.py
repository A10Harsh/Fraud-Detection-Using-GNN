"""Fixed-threshold baseline metrics and diagnostic curves for binary fraud models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def evaluate_binary(
    labels: np.ndarray,
    probabilities: np.ndarray,
    *,
    threshold: float = 0.5,
    recall_fpr_limit: float = 0.01,
) -> dict[str, Any]:
    """Compute ranking and fixed-threshold metrics on one natural-distribution set."""
    y = np.asarray(labels)
    p = np.asarray(probabilities)
    if (
        y.ndim != 1
        or p.ndim != 1
        or len(y) != len(p)
        or not len(y)
        or not np.isin(y, [0, 1]).all()
        or len(np.unique(y)) != 2
        or not np.isfinite(p).all()
        or np.any((p < 0) | (p > 1))
    ):
        raise ValueError(
            "Evaluation needs aligned binary labels and finite probabilities"
        )
    if not 0 < threshold < 1 or not 0 < recall_fpr_limit < 1:
        raise ValueError("Threshold and FPR limit must be inside (0, 1)")
    decisions = (p >= threshold).astype(int)
    true_negative, false_positive, false_negative, true_positive = (
        int(value) for value in confusion_matrix(y, decisions, labels=[0, 1]).ravel()
    )
    false_positive_rate = false_positive / (false_positive + true_negative)
    fpr, tpr, _ = roc_curve(y, p)
    return {
        "rows": len(y),
        "fraud_count": int(y.sum()),
        "fraud_prevalence": float(np.mean(y)),
        "average_precision": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "precision": float(precision_score(y, decisions, zero_division=0)),
        "recall": float(recall_score(y, decisions, zero_division=0)),
        "f1": float(f1_score(y, decisions, zero_division=0)),
        "false_positive_rate": false_positive_rate,
        "accuracy": float(accuracy_score(y, decisions)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "recall_at_1pct_fpr": float(np.max(tpr[fpr <= recall_fpr_limit])),
        "confusion_matrix": {
            "tn": true_negative,
            "fp": false_positive,
            "fn": false_negative,
            "tp": true_positive,
        },
    }


def save_diagnostic_curves(
    labels: np.ndarray,
    probabilities: np.ndarray,
    evaluation_history: dict[str, dict[str, list[float]]],
    output_dir: Path,
) -> list[Path]:
    """Save ROC, stepwise PR and native AUCPR learning curves."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fpr, tpr, _ = roc_curve(labels, probabilities)
    precision, recall, _ = precision_recall_curve(labels, probabilities)
    plots: list[Path] = []
    figure, axis = plt.subplots(figsize=(6, 4))
    axis.plot(fpr, tpr, label="Validation ROC")
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    axis.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    axis.legend()
    plots.append(output_dir / "roc.png")
    figure.tight_layout()
    figure.savefig(plots[-1], dpi=140)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(6, 4))
    axis.step(recall, precision, where="post", label="Validation PR")
    axis.axhline(
        float(np.mean(labels)), linestyle="--", color="gray", label="Prevalence"
    )
    axis.set(xlabel="Recall", ylabel="Precision", title="Precision–recall")
    axis.legend()
    plots.append(output_dir / "precision_recall.png")
    figure.tight_layout()
    figure.savefig(plots[-1], dpi=140)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(6, 4))
    for split in ("train", "validation"):
        values = evaluation_history.get(split, {}).get("aucpr")
        if not values:
            raise ValueError(f"Missing native AUCPR history for {split}")
        axis.plot(range(1, len(values) + 1), values, label=split)
    axis.set(xlabel="Boosting round", ylabel="XGBoost native AUCPR", title="Learning")
    axis.legend()
    plots.append(output_dir / "learning_aucpr.png")
    figure.tight_layout()
    figure.savefig(plots[-1], dpi=140)
    plt.close(figure)
    return plots
