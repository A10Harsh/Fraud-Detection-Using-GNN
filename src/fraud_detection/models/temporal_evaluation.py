"""Exploratory timestamp-preserving diagnostics for frozen validation predictions."""

from __future__ import annotations

import statistics
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from fraud_detection.eda.access import scan_validation
from fraud_detection.models.evaluation import evaluate_binary
from fraud_detection.models.xgboost import XGBoostTrainingError


def chronological_windows(offsets: np.ndarray, count: int = 4) -> list[tuple[int, int]]:
    """Place near-equal row cuts after complete, sorted timestamp groups."""
    values = np.asarray(offsets)
    if (
        values.ndim != 1
        or len(values) < count * 2
        or not np.issubdtype(values.dtype, np.integer)
        or np.any(values[1:] < values[:-1])
    ):
        raise XGBoostTrainingError("Validation offsets must be sorted integer values")
    ends = np.r_[np.flatnonzero(values[1:] != values[:-1]) + 1, len(values)]
    cuts = [
        int(ends[np.argmin(np.abs(ends - len(values) * index / count))])
        for index in range(1, count)
    ]
    bounds = [0, *cuts, len(values)]
    if any(left >= right for left, right in zip(bounds, bounds[1:], strict=False)):
        raise XGBoostTrainingError("Timestamp groups cannot form four nonempty windows")
    return list(zip(bounds[:-1], bounds[1:], strict=True))


def _temporal_report(
    root: Path, labels: np.ndarray, predictions: dict[str, np.ndarray]
) -> dict[str, Any]:
    offsets = (
        scan_validation(root / "data/splits/validation.parquet")
        .select("TransactionDT")
        .collect()["TransactionDT"]
        .to_numpy()
    )
    if len(offsets) != len(labels):
        raise XGBoostTrainingError("Validation offsets and labels are misaligned")
    windows = []
    for number, (start, end) in enumerate(chronological_windows(offsets), start=1):
        window = {
            "window": number,
            "start_row": start,
            "end_row": end,
            "min_offset": int(offsets[start]),
            "max_offset": int(offsets[end - 1]),
            "models": {},
        }
        for name, probabilities in predictions.items():
            measured = evaluate_binary(labels[start:end], probabilities[start:end])
            measured["ap_lift_over_prevalence"] = (
                measured["average_precision"] / measured["fraud_prevalence"]
            )
            window["models"][name] = measured
        windows.append(window)
    variability = {
        name: {
            metric: statistics.pstdev(
                window["models"][name][metric] for window in windows
            )
            for metric in (
                "average_precision",
                "roc_auc",
                "recall_at_1pct_fpr",
                "ap_lift_over_prevalence",
            )
        }
        for name in predictions
    }
    return {"windows": windows, "population_std": variability}


def _plot_temporal(report: dict[str, Any], path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    windows = report["windows"]
    for name in windows[0]["models"]:
        axes[0].plot(
            range(1, 5),
            [row["models"][name]["average_precision"] for row in windows],
            marker="o",
            label=name,
        )
        axes[1].plot(
            range(1, 5),
            [row["models"][name]["ap_lift_over_prevalence"] for row in windows],
            marker="o",
            label=name,
        )
    axes[0].set(ylabel="Average precision", xlabel="Validation window")
    axes[1].set(ylabel="AP / fraud prevalence", xlabel="Validation window")
    for axis in axes:
        axis.set_xticks(range(1, 5))
        axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)
