"""Reusable train-only numerical, outlier and categorical summaries."""

from __future__ import annotations

import math
from typing import Any

import polars as pl

from fraud_detection.errors import DataValidationError


def numeric_distribution(
    frame: pl.LazyFrame, column: str
) -> dict[str, float | int | None]:
    """Compute full-population numerical summaries, excluding null and NaN."""
    dtype = frame.collect_schema().get(column)
    if dtype is None or not dtype.is_numeric():
        raise DataValidationError(f"Numerical column missing or invalid: {column}")
    value = pl.col(column).cast(pl.Float64)
    valid = frame.select(value.alias(column)).filter(value.is_finite())
    row = (
        valid.select(
            pl.len().alias("count"),
            value.mean().alias("mean"),
            value.median().alias("median"),
            value.var().alias("variance"),
            value.std().alias("std"),
            value.quantile(0.01).alias("p01"),
            value.quantile(0.05).alias("p05"),
            value.quantile(0.25).alias("q1"),
            value.quantile(0.75).alias("q3"),
            value.quantile(0.95).alias("p95"),
            value.quantile(0.99).alias("p99"),
            value.min().alias("min"),
            value.max().alias("max"),
            value.skew().alias("skewness"),
            value.kurtosis().alias("kurtosis"),
            (value == 0).sum().alias("zero_count"),
        )
        .collect(engine="streaming")
        .row(0, named=True)
    )
    if row["count"] == 0:
        raise DataValidationError(f"No finite values for {column}")
    result = {
        key: (float(item) if item is not None else None) for key, item in row.items()
    }
    result["count"] = int(row["count"])
    result["zero_count"] = int(row["zero_count"])
    result["zero_rate"] = row["zero_count"] / row["count"]
    result["iqr"] = row["q3"] - row["q1"]
    return result


def iqr_flag(column: str, lower: float, upper: float) -> pl.Expr:
    """Mark finite values outside inclusive Tukey fences."""
    value = pl.col(column).cast(pl.Float64)
    return value.is_finite() & ((value < lower) | (value > upper))


def modified_z_flag(column: str, median: float, mad: float) -> pl.Expr:
    """Mark absolute modified Z-score above 3.5; zero MAD yields false."""
    if mad <= 0 or not math.isfinite(mad):
        return pl.lit(False)
    value = pl.col(column).cast(pl.Float64)
    return value.is_finite() & (0.6745 * (value - median).abs() / mad > 3.5)


def outlier_summary(frame: pl.LazyFrame, column: str) -> dict[str, Any]:
    """Compare IQR and MAD rules without changing or dropping observations."""
    summary = numeric_distribution(frame, column)
    median = float(summary["median"])
    iqr = float(summary["iqr"])
    lower = float(summary["q1"]) - 1.5 * iqr
    upper = float(summary["q3"]) + 1.5 * iqr
    value = pl.col(column).cast(pl.Float64)
    mad = (
        frame.select((value - median).abs().filter(value.is_finite()).median())
        .collect(engine="streaming")
        .item()
    )
    mad = float(mad) if mad is not None else 0.0
    iqr_indicator = iqr_flag(column, lower, upper)
    mad_indicator = modified_z_flag(column, median, mad)
    counts = (
        frame.select(
            iqr_indicator.sum().alias("iqr_count"),
            mad_indicator.sum().alias("modified_z_count"),
            (iqr_indicator & mad_indicator).sum().alias("both_count"),
        )
        .collect(engine="streaming")
        .row(0, named=True)
    )
    valid_count = int(summary["count"])
    return {
        "feature": column,
        "valid_count": valid_count,
        "iqr_lower": lower,
        "iqr_upper": upper,
        "iqr_count": int(counts["iqr_count"]),
        "iqr_pct": 100 * counts["iqr_count"] / valid_count,
        "median": median,
        "mad": mad,
        "modified_z_status": "defined" if mad > 0 else "undefined_zero_mad",
        "modified_z_count": int(counts["modified_z_count"]),
        "modified_z_pct": 100 * counts["modified_z_count"] / valid_count,
        "both_count": int(counts["both_count"]),
    }


def categorical_frequency(
    frame: pl.LazyFrame, column: str, *, rare_below: int = 100
) -> tuple[dict[str, Any], pl.DataFrame]:
    """Count categories including missing; flag support below a fixed threshold."""
    if column not in frame.collect_schema():
        raise DataValidationError(f"Unknown categorical column: {column}")
    if rare_below < 1:
        raise ValueError("rare_below must be positive")
    category = pl.col(column).cast(pl.String).fill_null("<MISSING>").alias("category")
    counts = (
        frame.select(category)
        .group_by("category")
        .agg(pl.len().alias("transactions"))
        .sort(["transactions", "category"], descending=[True, False])
        .collect(engine="streaming")
    )
    if counts.is_empty():
        raise DataValidationError(f"Empty categorical input for {column}")
    total = int(counts["transactions"].sum())
    counts = counts.with_columns(
        (pl.col("transactions") / total).alias("share"),
        (pl.col("transactions") < rare_below).alias("rare"),
    )
    summary = {
        "feature": column,
        "categories": counts.height,
        "dominant_share": counts["share"][0],
        "missing_count": counts.filter(pl.col("category") == "<MISSING>")[
            "transactions"
        ].sum(),
        "rare_categories": counts.filter(pl.col("rare")).height,
        "rare_rows": counts.filter(pl.col("rare"))["transactions"].sum(),
        "rare_below": rare_below,
    }
    return summary, counts
