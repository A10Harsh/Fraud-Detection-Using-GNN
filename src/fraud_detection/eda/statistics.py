"""Exploratory missingness association tests and multiplicity correction."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.stats import chi2_contingency, mannwhitneyu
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
        if any(not np.isfinite(value) or not 0 <= value <= 1 for value in p_values):
            raise ValueError("Tested p-values must be finite probabilities")
        rejected, adjusted, _, _ = multipletests(p_values, alpha=alpha, method="fdr_bh")
        for index, is_rejected, adjusted_p in zip(
            indices, rejected, adjusted, strict=True
        ):
            output[index]["adjusted_p_value"] = float(adjusted_p)
            output[index]["significant_fdr"] = bool(is_rejected)
    return output


def cliffs_delta_from_u(u_statistic: float, first_n: int, second_n: int) -> float:
    """Derive signed Cliff's delta from U with the first group ordered first."""
    if first_n < 1 or second_n < 1:
        raise ValueError("Cliff's delta requires two nonempty groups")
    return 2 * u_statistic / (first_n * second_n) - 1


def mann_whitney_summary(
    fraud: np.ndarray, legitimate: np.ndarray, *, minimum_group: int = 20
) -> dict[str, float | int | str | None]:
    """Apply two-sided asymptotic Mann–Whitney U to finite class values."""
    if minimum_group < 1:
        raise ValueError("minimum_group must be positive")
    first = np.asarray(fraud, dtype=float)
    second = np.asarray(legitimate, dtype=float)
    if first.ndim != 1 or second.ndim != 1:
        raise ValueError("Mann–Whitney inputs must be vectors")
    first, second = first[np.isfinite(first)], second[np.isfinite(second)]
    result: dict[str, float | int | str | None] = {
        "fraud_n": int(first.size),
        "legitimate_n": int(second.size),
        "fraud_median": float(np.median(first)) if first.size else None,
        "legitimate_median": float(np.median(second)) if second.size else None,
        "fraud_iqr": float(np.percentile(first, 75) - np.percentile(first, 25))
        if first.size
        else None,
        "legitimate_iqr": float(np.percentile(second, 75) - np.percentile(second, 25))
        if second.size
        else None,
        "u_statistic": None,
        "p_value": None,
        "cliffs_delta": None,
    }
    if min(first.size, second.size) < minimum_group:
        return dict(result, status="insufficient_group")
    if np.min(first) == np.max(first) == np.min(second) == np.max(second):
        return dict(result, status="constant")
    tested = mannwhitneyu(first, second, alternative="two-sided", method="asymptotic")
    return dict(
        result,
        status="tested",
        u_statistic=float(tested.statistic),
        p_value=float(tested.pvalue),
        cliffs_delta=cliffs_delta_from_u(
            float(tested.statistic), first.size, second.size
        ),
    )


def chi_square_categories(
    table: np.ndarray, *, minimum_expected: float = 5.0
) -> dict[str, float | int | str | None]:
    """Test a category-by-label table with uncorrected Cramér's V."""
    if minimum_expected <= 0:
        raise ValueError("minimum_expected must be positive")
    counts = np.asarray(table, dtype=np.int64)
    if (
        counts.ndim != 2
        or counts.shape[0] < 2
        or counts.shape[1] != 2
        or np.any(counts < 0)
    ):
        raise ValueError("Expected a nonnegative category-by-binary-label table")
    if (
        counts.sum() == 0
        or np.any(counts.sum(axis=0) == 0)
        or np.any(counts.sum(axis=1) == 0)
    ):
        return {
            "status": "constant_or_empty",
            "chi_square": None,
            "degrees_freedom": None,
            "p_value": None,
            "cramers_v": None,
            "min_expected": None,
        }
    statistic, p_value, degrees, expected = chi2_contingency(counts, correction=False)
    smallest = float(expected.min())
    if smallest < minimum_expected:
        return {
            "status": "sparse_expected",
            "chi_square": None,
            "degrees_freedom": degrees,
            "p_value": None,
            "cramers_v": None,
            "min_expected": smallest,
        }
    return {
        "status": "tested",
        "chi_square": float(statistic),
        "degrees_freedom": int(degrees),
        "p_value": float(p_value),
        "cramers_v": float(np.sqrt(statistic / counts.sum())),
        "min_expected": smallest,
    }


def mutual_information_scores(
    features: np.ndarray,
    labels: np.ndarray,
    discrete_features: Sequence[bool],
    *,
    seed: int = 42,
    neighbors: int = 3,
) -> np.ndarray:
    """Estimate nonnegative feature–label MI with scikit-learn deterministically."""
    from sklearn.feature_selection import mutual_info_classif

    values = np.asarray(features, dtype=float)
    target = np.asarray(labels)
    if values.ndim != 2 or target.ndim != 1 or values.shape[0] != target.size:
        raise ValueError("MI features and labels have incompatible shapes")
    if values.shape[1] != len(discrete_features) or values.shape[0] < 2:
        raise ValueError("MI needs a nonempty feature matrix and discrete mask")
    if (
        not np.isfinite(values).all()
        or neighbors < 1
        or set(np.unique(target)) != {0, 1}
    ):
        raise ValueError("MI needs finite features, valid neighbors and binary labels")
    return mutual_info_classif(
        values,
        target,
        discrete_features=np.asarray(discrete_features, dtype=bool),
        random_state=seed,
        n_neighbors=neighbors,
    )
