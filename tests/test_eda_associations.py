"""Synthetic class, category, amount-band and outlier comparisons."""

import math

import polars as pl
import pytest

from fraud_detection.eda.associations import (
    amount_band_summary,
    category_fraud_summary,
    class_numeric_summary,
    fraud_lift,
    outlier_target_summary,
)
from fraud_detection.eda.distributions import outlier_summary
from fraud_detection.errors import DataValidationError


def sample() -> pl.LazyFrame:
    """Build a small labelled frame with exact band boundaries."""
    return pl.DataFrame(
        {
            "TransactionAmt": [0.0, 25.0, 49.0, 50.0, 100.0, 1000.0],
            "isFraud": [0, 1, 0, 0, 1, 1],
            "ProductCD": ["W", "W", "C", "C", "C", None],
        }
    ).lazy()


def test_class_numeric_summary() -> None:
    rows = class_numeric_summary(sample(), "TransactionAmt")
    assert rows["isFraud"].to_list() == [0, 1]
    assert rows["valid_n"].to_list() == [3, 3]
    assert rows.filter(pl.col("isFraud") == 1)["median"][0] == 100.0


def test_category_rates_lift_contribution_and_support() -> None:
    baseline, rows = category_fraud_summary(sample(), "ProductCD", minimum_support=3)
    assert baseline == 0.5
    product_w = rows.filter(pl.col("category") == "W").row(0, named=True)
    assert product_w["fraud_rate"] == 0.5
    assert product_w["fraud_lift"] == 1
    assert product_w["fraud_contribution"] == pytest.approx(1 / 3)
    assert not product_w["supported"]
    assert rows.filter(pl.col("category") == "C")["supported"][0]


def test_zero_baseline_and_invalid_rates() -> None:
    assert fraud_lift(0, 0) is None
    with pytest.raises(ValueError, match="probabilities"):
        fraud_lift(1.1, 0.5)
    baseline, rows = category_fraud_summary(
        sample().with_columns(pl.lit(0).alias("isFraud")), "ProductCD"
    )
    assert baseline == 0
    assert rows["fraud_lift"].null_count() == rows.height


def test_amount_band_boundaries_and_counts() -> None:
    rows = amount_band_summary(sample(), [0, 25, 50, 100, math.inf])
    mapping = {row["band"]: row for row in rows.to_dicts()}
    assert mapping["[0, 25)"]["transactions"] == 1
    assert mapping["[25, 50)"]["transactions"] == 2
    assert mapping["[50, 100)"]["transactions"] == 1
    assert mapping["[100, inf)"]["transactions"] == 2
    assert mapping["[100, inf)"]["fraud"] == 2


def test_invalid_edges_and_amounts() -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        amount_band_summary(sample(), [0, 25, 25, math.inf])
    with pytest.raises(DataValidationError, match="inside bands"):
        amount_band_summary(
            sample().with_columns(pl.lit(-1.0).alias("TransactionAmt")),
            [0, 25, math.inf],
        )


def test_outlier_target_comparison() -> None:
    frame = pl.DataFrame(
        {"TransactionAmt": [1.0, 2.0, 3.0, 4.0, 20.0], "isFraud": [0, 0, 0, 1, 1]}
    ).lazy()
    rule = outlier_summary(frame, "TransactionAmt")
    result = outlier_target_summary(frame, "TransactionAmt", rule, method="iqr")
    assert result["outlier_n"] == 1
    assert result["outlier_fraud"] == 1
    assert result["outlier_fraud_rate"] == 1
    assert result["fraud_capture_rate"] == 0.5
    with pytest.raises(ValueError, match="Unknown outlier"):
        outlier_target_summary(frame, "TransactionAmt", rule, method="unknown")
