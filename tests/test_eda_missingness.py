"""Synthetic tests for missingness profiles and exploratory association tests."""

from __future__ import annotations

import math

import polars as pl
import pytest

from fraud_detection.eda.missingness import (
    contingency_table,
    feature_missingness,
    fraud_prevalence,
    missingness_indicators,
    severity,
    transaction_missingness,
)
from fraud_detection.eda.statistics import (
    adjust_missingness_family,
    chi_square_missingness,
)
from fraud_detection.errors import DataValidationError


def sample_frame() -> pl.LazyFrame:
    """Return a small typed frame with null, NaN and entirely absent fields."""
    return pl.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4],
            "isFraud": [0, 0, 1, 1],
            "identity_available": [True, False, True, False],
            "ProductCD": ["W", "W", "C", "C"],
            "amount": [1.0, None, math.nan, 4.0],
            "empty": pl.Series("empty", [None] * 4, dtype=pl.String),
        }
    ).lazy()


def test_feature_profile_counts_null_nan_and_all_missing() -> None:
    result = feature_missingness(sample_frame(), ["amount", "empty"])
    amount = result.filter(pl.col("feature") == "amount").row(0, named=True)
    empty = result.filter(pl.col("feature") == "empty").row(0, named=True)
    assert (amount["null_count"], amount["nan_count"], amount["missing_pct"]) == (
        1,
        1,
        50.0,
    )
    assert empty["severity"] == "all_missing"
    assert empty["missing_count"] == 4


def test_transaction_counts_and_indicators() -> None:
    row_counts = transaction_missingness(sample_frame(), ["amount", "empty"])
    assert row_counts.select("missing_features").collect().to_series().to_list() == [
        1,
        2,
        2,
        1,
    ]
    indicator = missingness_indicators(sample_frame(), ["amount"])
    assert indicator.collect()["amount__missing"].to_list() == [
        False,
        True,
        True,
        False,
    ]


def test_contingency_and_prevalence() -> None:
    table = contingency_table(sample_frame(), "amount")
    assert table == [[1, 1], [1, 1]]
    assert fraud_prevalence(table)["missing_fraud_rate"] == 0.5
    assert contingency_table(sample_frame(), "empty") == [[0, 0], [2, 2]]


def test_empty_and_bad_columns() -> None:
    with pytest.raises(DataValidationError, match="empty dataset"):
        feature_missingness(sample_frame().filter(pl.lit(False)))
    with pytest.raises(DataValidationError, match="empty or unknown"):
        feature_missingness(sample_frame(), ["unknown"])
    with pytest.raises(DataValidationError, match="ID and target"):
        transaction_missingness(sample_frame(), ["isFraud"])


@pytest.mark.parametrize(
    "percentage, expected",
    [
        (0, "complete"),
        (5, "low"),
        (20, "moderate"),
        (80, "high"),
        (99, "very_high"),
        (100, "all_missing"),
    ],
)
def test_severity_boundaries(percentage: float, expected: str) -> None:
    assert severity(percentage) == expected


def test_chi_square_effect_and_sparse_guard() -> None:
    tested = chi_square_missingness([[80, 20], [20, 20]])
    assert tested["status"] == "tested"
    assert tested["chi_square"] > 0
    assert tested["p_value"] < 0.05
    assert 0 < tested["cramers_v"] < 1
    assert chi_square_missingness([[100, 1], [1, 0]])["status"] == "sparse_expected"
    assert chi_square_missingness([[2, 2], [0, 0]])["status"] == "constant_or_empty"


def test_bh_family_only_adjusts_tested() -> None:
    results = [
        {"status": "tested", "p_value": 0.01},
        {"status": "tested", "p_value": 0.04},
        {"status": "tested", "p_value": 0.2},
        {"status": "sparse_expected", "p_value": None},
    ]
    adjusted = adjust_missingness_family(results)
    assert adjusted[0]["adjusted_p_value"] == pytest.approx(0.03)
    assert adjusted[1]["adjusted_p_value"] == pytest.approx(0.06)
    assert adjusted[2]["adjusted_p_value"] == pytest.approx(0.2)
    assert adjusted[3]["adjusted_p_value"] is None
