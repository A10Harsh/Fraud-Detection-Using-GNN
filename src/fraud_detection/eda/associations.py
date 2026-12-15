"""Descriptive train-only feature relationships with the binary fraud label."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import polars as pl

from fraud_detection.eda.distributions import iqr_flag, modified_z_flag
from fraud_detection.errors import DataValidationError


def fraud_lift(category_rate: float, baseline_rate: float) -> float | None:
    """Return category prevalence divided by baseline, or undefined at zero."""
    if not 0 <= category_rate <= 1 or not 0 <= baseline_rate <= 1:
        raise ValueError("Fraud rates must be probabilities")
    return category_rate / baseline_rate if baseline_rate > 0 else None


def class_numeric_summary(frame: pl.LazyFrame, column: str) -> pl.DataFrame:
    """Calculate valid class-wise amount or feature distribution summaries."""
    dtype = frame.collect_schema().get(column)
    if dtype is None or not dtype.is_numeric():
        raise DataValidationError(f"Invalid numerical feature: {column}")
    value = pl.col(column).cast(pl.Float64)
    result = (
        frame.filter(value.is_finite())
        .group_by("isFraud")
        .agg(
            pl.len().alias("valid_n"),
            value.mean().alias("mean"),
            value.median().alias("median"),
            value.std().alias("std"),
            value.quantile(0.05).alias("p05"),
            value.quantile(0.25).alias("q1"),
            value.quantile(0.75).alias("q3"),
            value.quantile(0.95).alias("p95"),
        )
        .sort("isFraud")
        .collect(engine="streaming")
        .with_columns((pl.col("q3") - pl.col("q1")).alias("iqr"))
    )
    if result.is_empty():
        raise DataValidationError(f"No finite observations for {column}")
    return result.with_columns(pl.lit(column).alias("feature")).select(
        "feature", pl.all().exclude("feature")
    )


def category_fraud_summary(
    frame: pl.LazyFrame, column: str, *, minimum_support: int = 200
) -> tuple[float, pl.DataFrame]:
    """Compute category fraud counts, rate, lift and support flags."""
    if column not in frame.collect_schema():
        raise DataValidationError(f"Unknown categorical feature: {column}")
    if minimum_support < 1:
        raise ValueError("minimum_support must be positive")
    total = (
        frame.select(pl.len().alias("rows"), pl.col("isFraud").sum().alias("fraud"))
        .collect(engine="streaming")
        .row(0, named=True)
    )
    if total["rows"] == 0:
        raise DataValidationError("Cannot summarize an empty dataset")
    baseline = total["fraud"] / total["rows"]
    category = pl.col(column).cast(pl.String).fill_null("<MISSING>").alias("category")
    table = (
        frame.select(category, "isFraud")
        .group_by("category")
        .agg(pl.len().alias("transactions"), pl.col("isFraud").sum().alias("fraud"))
        .with_columns(
            (pl.col("transactions") - pl.col("fraud")).alias("legitimate"),
            (pl.col("fraud") / pl.col("transactions")).alias("fraud_rate"),
            (pl.col("transactions") >= minimum_support).alias("supported"),
        )
        .with_columns(
            (pl.col("fraud_rate") - baseline).alias("rate_difference"),
            (
                pl.col("fraud_rate") / baseline
                if baseline > 0
                else pl.lit(None, dtype=pl.Float64)
            ).alias("fraud_lift"),
            (
                pl.col("fraud") / total["fraud"] if total["fraud"] > 0 else pl.lit(0.0)
            ).alias("fraud_contribution"),
        )
        .sort(["transactions", "category"], descending=[True, False])
        .collect(engine="streaming")
        .with_columns(pl.lit(column).alias("feature"))
        .select("feature", pl.all().exclude("feature"))
    )
    return baseline, table


def amount_band_summary(frame: pl.LazyFrame, edges: Sequence[float]) -> pl.DataFrame:
    """Aggregate left-closed amount bands from documented fixed boundaries."""
    boundaries = [float(edge) for edge in edges]
    if len(boundaries) < 3 or boundaries[0] < 0 or not math.isinf(boundaries[-1]):
        raise ValueError("Amount edges need a nonnegative start and +infinity end")
    if any(
        not left < right or not math.isfinite(left)
        for left, right in zip(boundaries[:-1], boundaries[1:], strict=True)
    ):
        raise ValueError("Amount edges must be strictly increasing")
    value = pl.col("TransactionAmt")
    quality = (
        frame.select(
            pl.len().alias("rows"),
            value.null_count().alias("nulls"),
            ((value < boundaries[0]) | ~value.is_finite()).sum().alias("invalid"),
        )
        .collect(engine="streaming")
        .row(0, named=True)
    )
    if not quality["rows"] or quality["nulls"] or quality["invalid"]:
        raise DataValidationError("Amounts must be nonempty, finite and inside bands")
    labels = [
        f"[{left:g}, {right:g})"
        for left, right in zip(boundaries[:-1], boundaries[1:], strict=True)
    ]
    return (
        frame.with_columns(
            value.cut(breaks=boundaries[1:-1], labels=labels, left_closed=True).alias(
                "band"
            )
        )
        .group_by("band")
        .agg(
            pl.len().alias("transactions"),
            pl.col("isFraud").sum().alias("fraud"),
            value.sum().alias("amount_total"),
            value.filter(pl.col("isFraud") == 1).sum().alias("fraud_amount"),
        )
        .with_columns(
            (pl.col("transactions") - pl.col("fraud")).alias("legitimate"),
            (pl.col("fraud") / pl.col("transactions")).alias("fraud_rate"),
        )
        .sort("band")
        .collect(engine="streaming")
    )


def outlier_target_summary(
    frame: pl.LazyFrame, column: str, report: dict[str, Any], *, method: str
) -> dict[str, float | int | str | None]:
    """Compare fraud prevalence in one descriptive outlier flag and its complement."""
    if method == "iqr":
        flag = iqr_flag(column, float(report["iqr_lower"]), float(report["iqr_upper"]))
    elif method == "modified_z":
        if report["modified_z_status"] != "defined":
            return {"feature": column, "method": method, "status": "undefined_zero_mad"}
        flag = modified_z_flag(column, float(report["median"]), float(report["mad"]))
    else:
        raise ValueError(f"Unknown outlier method: {method}")
    value = pl.col(column).cast(pl.Float64)
    table = (
        frame.filter(value.is_finite())
        .group_by(flag.alias("outlier"))
        .agg(pl.len().alias("n"), pl.col("isFraud").sum().alias("fraud"))
        .collect(engine="streaming")
    )
    counts = {bool(row["outlier"]): row for row in table.to_dicts()}
    outliers = counts.get(True, {"n": 0, "fraud": 0})
    regular = counts.get(False, {"n": 0, "fraud": 0})
    total_n = outliers["n"] + regular["n"]
    total_fraud = outliers["fraud"] + regular["fraud"]
    baseline = total_fraud / total_n if total_n else 0.0
    outlier_rate = outliers["fraud"] / outliers["n"] if outliers["n"] else None
    regular_rate = regular["fraud"] / regular["n"] if regular["n"] else None
    return {
        "feature": column,
        "method": method,
        "status": "descriptive",
        "outlier_n": outliers["n"],
        "outlier_fraud": outliers["fraud"],
        "outlier_fraud_rate": outlier_rate,
        "regular_n": regular["n"],
        "regular_fraud": regular["fraud"],
        "regular_fraud_rate": regular_rate,
        "baseline_fraud_rate": baseline,
        "outlier_lift": fraud_lift(outlier_rate, baseline)
        if outlier_rate is not None
        else None,
        "fraud_capture_rate": outliers["fraud"] / total_fraud if total_fraud else None,
    }
