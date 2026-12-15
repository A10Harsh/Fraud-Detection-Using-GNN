"""Exploratory missingness association tests and multiplicity correction."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.stats import chi2_contingency
from statsmodels.stats.multitest import multipletests


def chi_square_missingness(
    table: Sequence[Sequence[int]], *, minimum_expected: float = 5.0
) -> dict[str, float | int | str | None]:
    """Test a 2x2 table only when both groups and expected cells are adequate."""
    counts = np.asarray(table, dtype=np.int64)
    if counts.shape != (2, 2) or np.any(counts < 0):
        raise ValueError("Missingness association requires a nonnegative 2x2 table")
    if (
        counts.sum() == 0
        or np.any(counts.sum(axis=0) == 0)
        or np.any(counts.sum(axis=1) == 0)
    ):
        return {
            "status": "constant_or_empty",
            "chi_square": None,
            "p_value": None,
            "cramers_v": None,
            "min_expected": None,
        }
    statistic, p_value, _, expected = chi2_contingency(counts, correction=False)
    smallest = float(expected.min())
    if smallest < minimum_expected:
        return {
            "status": "sparse_expected",
            "chi_square": None,
            "p_value": None,
            "cramers_v": None,
            "min_expected": smallest,
        }
    return {
        "status": "tested",
        "chi_square": float(statistic),
        "p_value": float(p_value),
        "cramers_v": float(np.sqrt(statistic / counts.sum())),
        "min_expected": smallest,
    }


def adjust_missingness_family(
    results: Sequence[dict[str, float | int | str | None]], alpha: float = 0.05
) -> list[dict[str, float | int | str | bool | None]]:
    """Apply Benjamini–Hochberg to tested members of one declared family."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between zero and one")
    output = [
        dict(result, adjusted_p_value=None, significant_fdr=False) for result in results
    ]
    indices = [
        index for index, result in enumerate(results) if result["status"] == "tested"
    ]
    if indices:
        p_values = [float(results[index]["p_value"]) for index in indices]
        rejected, adjusted, _, _ = multipletests(p_values, alpha=alpha, method="fdr_bh")
        for index, is_rejected, adjusted_p in zip(
            indices, rejected, adjusted, strict=True
        ):
            output[index]["adjusted_p_value"] = float(adjusted_p)
            output[index]["significant_fdr"] = bool(is_rejected)
    return output
