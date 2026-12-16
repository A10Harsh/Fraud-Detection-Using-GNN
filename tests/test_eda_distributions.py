"""Numerical distribution and outlier rules on synthetic fixtures."""

import math

import polars as pl
import pytest

from fraud_detection.eda.distributions import (
    categorical_frequency,
    numeric_distribution,
    outlier_summary,
)
from fraud_detection.errors import DataValidationError


def test_numeric_summary_excludes_null_nan_and_infinity() -> None:
    frame = pl.DataFrame({"x": [0.0, 1.0, 2.0, None, math.nan, math.inf]}).lazy()
    result = numeric_distribution(frame, "x")
    assert result["count"] == 3
    assert result["mean"] == pytest.approx(1)
    assert result["median"] == 1
    assert result["iqr"] == 1
    assert result["zero_count"] == 1


def test_iqr_and_modified_z_rules() -> None:
    frame = pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 20.0]}).lazy()
    result = outlier_summary(frame, "x")
    assert result["iqr_lower"] == pytest.approx(-1)
    assert result["iqr_upper"] == pytest.approx(7)
    assert result["iqr_count"] == 1
    assert result["modified_z_count"] == 1
    assert result["both_count"] == 1


def test_constant_zero_mad() -> None:
    result = outlier_summary(pl.DataFrame({"x": [3.0] * 5}).lazy(), "x")
    assert result["modified_z_status"] == "undefined_zero_mad"
    assert result["modified_z_count"] == 0
    assert result["iqr_count"] == 0


def test_invalid_or_empty_numeric() -> None:
    with pytest.raises(DataValidationError, match="No finite values"):
        numeric_distribution(
            pl.DataFrame({"x": [None, None]}, schema={"x": pl.Float64}).lazy(), "x"
        )
    with pytest.raises(DataValidationError, match="Numerical column"):
        numeric_distribution(pl.DataFrame({"x": ["a"]}).lazy(), "x")


def test_categorical_frequency_and_rare_support() -> None:
    frame = pl.DataFrame({"product": ["W", "W", "W", "C", None]}).lazy()
    summary, table = categorical_frequency(frame, "product", rare_below=2)
    assert summary["categories"] == 3
    assert summary["dominant_share"] == pytest.approx(0.6)
    assert summary["rare_categories"] == 2
    assert summary["missing_count"] == 1
    assert table.filter(pl.col("category") == "<MISSING>")["transactions"][0] == 1


def test_empty_categorical_and_bad_threshold() -> None:
    frame = pl.DataFrame({"product": ["W"]}).lazy()
    with pytest.raises(ValueError, match="positive"):
        categorical_frequency(frame, "product", rare_below=0)
    with pytest.raises(DataValidationError, match="Empty categorical"):
        categorical_frequency(frame.filter(pl.lit(False)), "product")
