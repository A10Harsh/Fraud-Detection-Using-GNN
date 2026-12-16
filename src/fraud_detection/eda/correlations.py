"""Pairwise complete-case numerical correlations for exploratory EDA."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from scipy.stats import pearsonr, spearmanr


def pairwise_correlation(
    left: Sequence[float],
    right: Sequence[float],
    *,
    method: str,
    minimum_pairs: int = 200,
) -> dict[str, float | int | str | None]:
    """Return a correlation and valid count after pairwise finite filtering."""
    if minimum_pairs < 2:
        raise ValueError("minimum_pairs must be at least two")
    if method not in {"pearson", "spearman"}:
        raise ValueError("method must be pearson or spearman")
    x, y = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or x.size != y.size:
        raise ValueError("Correlation inputs must be equal-length vectors")
    valid = np.isfinite(x) & np.isfinite(y)
    count = int(valid.sum())
    if count < minimum_pairs:
        return {
            "status": "insufficient_pairs",
            "valid_pairs": count,
            "correlation": None,
        }
    x, y = x[valid], y[valid]
    if np.min(x) == np.max(x) or np.min(y) == np.max(y):
        return {"status": "constant", "valid_pairs": count, "correlation": None}
    coefficient = (
        pearsonr(x, y).statistic if method == "pearson" else spearmanr(x, y).statistic
    )
    return {
        "status": "calculated",
        "valid_pairs": count,
        "correlation": float(coefficient),
    }


def correlation_pairs(
    columns: Mapping[str, Sequence[float]], *, minimum_pairs: int = 200
) -> list[dict[str, float | int | str | None]]:
    """Calculate Pearson and Spearman for each unique feature pair."""
    names = list(columns)
    if len(names) < 2:
        raise ValueError("At least two numerical features are required")
    rows = []
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            pearson = pairwise_correlation(
                columns[left],
                columns[right],
                method="pearson",
                minimum_pairs=minimum_pairs,
            )
            spearman = pairwise_correlation(
                columns[left],
                columns[right],
                method="spearman",
                minimum_pairs=minimum_pairs,
            )
            rows.append(
                {
                    "left": left,
                    "right": right,
                    "valid_pairs": pearson["valid_pairs"],
                    "status": pearson["status"],
                    "pearson": pearson["correlation"],
                    "spearman": spearman["correlation"],
                    "absolute_difference": (
                        abs(
                            float(pearson["correlation"])
                            - float(spearman["correlation"])
                        )
                        if pearson["correlation"] is not None
                        and spearman["correlation"] is not None
                        else None
                    ),
                }
            )
    return rows


def threshold_pairs(
    rows: Sequence[Mapping[str, float | int | str | None]],
    *,
    threshold: float = 0.7,
    method: str = "pearson",
) -> list[Mapping[str, float | int | str | None]]:
    """Select calculated pairs exceeding a descriptive absolute threshold."""
    if not 0 < threshold <= 1 or method not in {"pearson", "spearman"}:
        raise ValueError("Invalid threshold or correlation method")
    return [
        row
        for row in rows
        if row[method] is not None and abs(float(row[method])) >= threshold
    ]
