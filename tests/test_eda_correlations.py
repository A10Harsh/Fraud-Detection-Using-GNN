"""Synthetic tests for pairwise complete-case correlations."""

import math

import pytest

from fraud_detection.eda.correlations import (
    correlation_pairs,
    pairwise_correlation,
    threshold_pairs,
)


def test_positive_negative_and_monotonic() -> None:
    x = [1, 2, 3, 4, 5]
    assert pairwise_correlation(x, x, method="pearson", minimum_pairs=3)[
        "correlation"
    ] == pytest.approx(1)
    assert pairwise_correlation(x, [-v for v in x], method="pearson", minimum_pairs=3)[
        "correlation"
    ] == pytest.approx(-1)
    assert pairwise_correlation(
        x, [1, 4, 9, 16, 25], method="spearman", minimum_pairs=3
    )["correlation"] == pytest.approx(1)


def test_complete_cases_constant_and_support() -> None:
    x = [1, 2, 3, 4, math.inf]
    y = [1, 2, None, 4, 5]
    result = pairwise_correlation(x, y, method="pearson", minimum_pairs=3)
    assert result["valid_pairs"] == 3
    assert result["correlation"] == pytest.approx(1)
    assert (
        pairwise_correlation(x, y, method="pearson", minimum_pairs=4)["status"]
        == "insufficient_pairs"
    )
    assert (
        pairwise_correlation([1, 1, 1], [1, 2, 3], method="spearman", minimum_pairs=2)[
            "status"
        ]
        == "constant"
    )


def test_pairs_threshold_and_invalid_inputs() -> None:
    rows = correlation_pairs({"a": [1, 2, 3, 4], "b": [4, 3, 2, 1]}, minimum_pairs=3)
    assert len(threshold_pairs(rows, threshold=0.95)) == 1
    with pytest.raises(ValueError):
        pairwise_correlation([1], [1, 2], method="pearson")
    with pytest.raises(ValueError):
        pairwise_correlation([1, 2], [1, 2], method="invalid")
    with pytest.raises(ValueError):
        threshold_pairs(rows, threshold=0)
