"""Portable calibration and shared threshold metrics for Phase 9B/C."""

from __future__ import annotations

import numpy as np


def fit_calibrators(
    raw: np.ndarray, probability: np.ndarray, labels: np.ndarray
) -> dict[str, dict]:
    """Fit Platt on raw margins and isotonic on probabilities, using fit rows only."""
    # Frozen JSON calibrators need only NumPy; fitting stays in the native environment.
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    if len(np.unique(labels)) != 2:
        raise ValueError("Calibration fitting needs both classes")
    platt = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    platt.fit(raw.reshape(-1, 1), labels)
    isotonic = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")
    isotonic.fit(probability, labels)
    return {
        "uncalibrated": {"method": "uncalibrated"},
        "platt": {
            "method": "platt",
            "coefficient": float(platt.coef_[0, 0]),
            "intercept": float(platt.intercept_[0]),
        },
        "isotonic": {
            "method": "isotonic",
            "x": isotonic.X_thresholds_.tolist(),
            "y": isotonic.y_thresholds_.tolist(),
        },
    }


def apply_calibrator(
    calibrator: dict, raw: np.ndarray, probability: np.ndarray
) -> np.ndarray:
    """Evaluate a JSON-portable calibrator without pickle or refitting."""
    method = calibrator["method"]
    if method == "uncalibrated":
        result = probability
    elif method == "platt":
        linear = calibrator["coefficient"] * raw + calibrator["intercept"]
        result = 1 / (1 + np.exp(-np.clip(linear, -80, 80)))
    elif method == "isotonic":
        x, y = np.asarray(calibrator["x"]), np.asarray(calibrator["y"])
        if (
            len(x) < 2
            or len(x) != len(y)
            or np.any(x[1:] <= x[:-1])
            or np.any(y[1:] < y[:-1])
        ):
            raise ValueError("Invalid frozen isotonic breakpoints")
        result = np.interp(probability, x, y)
    else:
        raise ValueError("Unknown calibration method")
    if not np.isfinite(result).all() or np.any((result < 0) | (result > 1)):
        raise ValueError("Calibrated probabilities are invalid")
    return result


def calibration_metrics(
    labels: np.ndarray, probability: np.ndarray, bins: int
) -> dict[str, float]:
    """Return proper scoring rules and equal-width ECE for the natural prevalence."""
    from sklearn.metrics import brier_score_loss, log_loss

    edges = np.linspace(0, 1, bins + 1)
    assignments = np.minimum(
        np.searchsorted(edges, probability, side="right") - 1, bins - 1
    )
    ece = sum(
        abs(labels[assignments == i].mean() - probability[assignments == i].mean())
        * np.mean(assignments == i)
        for i in range(bins)
        if np.any(assignments == i)
    )
    return {
        "brier": float(brier_score_loss(labels, probability)),
        "log_loss": float(log_loss(labels, np.clip(probability, 1e-15, 1 - 1e-15))),
        "ece": float(ece),
    }


def operating_points(
    labels: np.ndarray, probability: np.ndarray, config: dict
) -> dict[str, dict]:
    """Search every distinct score under identical FPR and review-capacity limits."""
    order = np.argsort(-probability, kind="stable")
    ranked = probability[order]
    positives = labels[order] == 1
    ends = np.r_[np.flatnonzero(ranked[1:] != ranked[:-1]) + 1, len(labels)]
    if len(np.unique(labels)) != 2 or not np.isfinite(probability).all():
        raise ValueError("Threshold search requires both classes and finite scores")
    tp = np.cumsum(positives)[ends - 1]
    alerts = ends
    thresholds = ranked[ends - 1]
    if ranked[0] < 1:
        # A score just above the maximum represents a valid zero-alert policy.
        thresholds = np.r_[np.nextafter(ranked[0], 1.0), thresholds]
        tp = np.r_[0, tp]
        alerts = np.r_[0, alerts]
    fp = alerts - tp
    fn = int(positives.sum()) - tp
    negatives = len(labels) - int(positives.sum())
    precision = np.divide(
        tp, alerts, out=np.zeros_like(tp, dtype=float), where=alerts > 0
    )
    recall = tp / int(positives.sum())
    fpr = fp / negatives
    review_rate = alerts / len(labels)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision, dtype=float),
        where=precision + recall > 0,
    )
    costs = config["hypothetical_costs"]
    cost = costs["review_per_alert"] * alerts + costs["missed_fraud"] * fn
    limits = config["constraints"]
    feasible = (fpr <= limits["max_false_positive_rate"] + 1e-12) & (
        review_rate <= limits["max_review_rate"] + 1e-12
    )
    if not feasible.any():
        raise ValueError("No threshold satisfies shared FPR and review constraints")

    def choose(mask: np.ndarray, objective: np.ndarray, largest: bool) -> dict:
        candidates = np.flatnonzero(mask)
        if not len(candidates):
            return {"feasible": False}
        values = objective[candidates]
        best = values.max() if largest else values.min()
        # Highest threshold wins objective ties, reducing alerts deterministically.
        index = int(
            candidates[np.flatnonzero(np.isclose(values, best, rtol=0, atol=1e-12))[0]]
        )
        return {
            "feasible": True,
            "threshold": float(thresholds[index]),
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "false_positive_rate": float(fpr[index]),
            "review_rate": float(review_rate[index]),
            "alerts": int(alerts[index]),
            "hypothetical_cost": float(cost[index]),
        }

    return {
        "max_f1": choose(feasible, f1, True),
        "max_recall_under_constraints": choose(feasible, recall, True),
        "max_precision_with_recall_floor": choose(
            feasible & (recall >= limits["min_recall_for_precision"]), precision, True
        ),
        "min_hypothetical_cost": choose(feasible, cost, False),
    }


def final_metrics(
    labels: np.ndarray, probability: np.ndarray, threshold: float, bins: int
) -> dict:
    """Evaluate the untouched final period at its previously selected threshold."""
    # Plotting/evaluation dependencies are unnecessary for frozen calibration.
    from fraud_detection.models.evaluation import evaluate_binary

    result = evaluate_binary(labels, probability, threshold=threshold)
    result.update(calibration_metrics(labels, probability, bins))
    result["threshold"] = threshold
    capacity = max(1, int(np.ceil(0.01 * len(labels))))
    top = np.argsort(-probability, kind="stable")[:capacity]
    result["precision_at_1pct"] = float(labels[top].mean())
    result["recall_at_1pct_review"] = float(labels[top].sum() / labels.sum())
    return result
