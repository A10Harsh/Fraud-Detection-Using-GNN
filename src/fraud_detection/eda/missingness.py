"""Reusable train-only missingness profiles and two-by-two summaries."""

from __future__ import annotations

from collections.abc import Sequence

import polars as pl

from fraud_detection.errors import DataValidationError


def missing_indicator(name: str, dtype: pl.DataType) -> pl.Expr:
    """Flag null or floating NaN values without changing the source column."""
    expression = pl.col(name).is_null()
    if dtype in (pl.Float32, pl.Float64):
        expression = expression | pl.col(name).is_nan().fill_null(False)
    return expression


def severity(percentage: float) -> str:
    """Assign a documented missingness band from a percentage in [0, 100]."""
    if not 0 <= percentage <= 100:
        raise ValueError("Missingness percentage must be between 0 and 100")
    if percentage == 0:
        return "complete"
    if percentage <= 5:
        return "low"
    if percentage <= 20:
        return "moderate"
    if percentage <= 80:
        return "high"
    if percentage < 100:
        return "very_high"
    return "all_missing"


def feature_missingness(
    frame: pl.LazyFrame, columns: Sequence[str] | None = None
) -> pl.DataFrame:
    """Count nulls and NaNs for selected columns in bounded scan batches."""
    schema = dict(frame.collect_schema())
    selected = list(columns) if columns is not None else list(schema)
    if not selected or (unknown := set(selected) - schema.keys()):
        invalid = sorted(unknown) if selected else selected
        raise DataValidationError(
            f"Missingness columns are empty or unknown: {invalid}"
        )
    rows = frame.select(pl.len()).collect(engine="streaming").item()
    if rows == 0:
        raise DataValidationError("Cannot profile missingness in an empty dataset")
    records: list[dict[str, str | int | float]] = []
    for start in range(0, len(selected), 24):
        batch = selected[start : start + 24]
        expressions: list[pl.Expr] = []
        for name in batch:
            expressions.append(pl.col(name).null_count().alias(f"{name}__null"))
            if schema[name] in (pl.Float32, pl.Float64):
                expressions.append(pl.col(name).is_nan().sum().alias(f"{name}__nan"))
        result = (
            frame.select(expressions).collect(engine="streaming").row(0, named=True)
        )
        for name in batch:
            nulls = int(result[f"{name}__null"])
            nans = int(result.get(f"{name}__nan", 0) or 0)
            missing = nulls + nans
            percentage = 100 * missing / rows
            records.append(
                {
                    "feature": name,
                    "dtype": str(schema[name]),
                    "null_count": nulls,
                    "nan_count": nans,
                    "missing_count": missing,
                    "missing_pct": percentage,
                    "severity": severity(percentage),
                }
            )
    return pl.DataFrame(records)


def transaction_missingness(
    frame: pl.LazyFrame, columns: Sequence[str]
) -> pl.LazyFrame:
    """Return temporary per-transaction missing counts, excluding ID and label."""
    schema = dict(frame.collect_schema())
    selected = list(columns)
    if not selected or set(selected) - schema.keys():
        raise DataValidationError(
            "Transaction missingness requires known feature columns"
        )
    if {"TransactionID", "isFraud"} & set(selected):
        raise DataValidationError("ID and target must not enter missing feature counts")
    indicators = [
        missing_indicator(name, schema[name]).cast(pl.UInt16) for name in selected
    ]
    return frame.select(
        "TransactionID",
        "isFraud",
        "identity_available",
        "ProductCD",
        pl.sum_horizontal(indicators).alias("missing_features"),
    )


def missingness_indicators(frame: pl.LazyFrame, columns: Sequence[str]) -> pl.LazyFrame:
    """Create selected temporary binary indicators for association analysis."""
    schema = dict(frame.collect_schema())
    if not columns or set(columns) - schema.keys():
        raise DataValidationError("Indicators require known feature columns")
    return frame.select(
        "TransactionID",
        "isFraud",
        *[
            missing_indicator(name, schema[name]).alias(f"{name}__missing")
            for name in columns
        ],
    )


def contingency_table(frame: pl.LazyFrame, feature: str) -> list[list[int]]:
    """Return observed/missing by legitimate/fraud counts as a 2x2 table."""
    dtype = frame.collect_schema().get(feature)
    if dtype is None:
        raise DataValidationError(f"Unknown contingency feature: {feature}")
    rows = (
        frame.select(missing_indicator(feature, dtype).alias("missing"), "isFraud")
        .group_by("missing", "isFraud")
        .agg(pl.len().alias("count"))
        .collect(engine="streaming")
        .to_dicts()
    )
    table = [[0, 0], [0, 0]]
    for row in rows:
        label = row["isFraud"]
        if label not in (0, 1):
            raise DataValidationError(f"Non-binary target in contingency for {feature}")
        table[int(row["missing"])][int(label)] = int(row["count"])
    return table


def fraud_prevalence(table: Sequence[Sequence[int]]) -> dict[str, float | int | None]:
    """Summarize class counts and rates for observed and missing groups."""
    observed, missing = table
    observed_total, missing_total = sum(observed), sum(missing)
    return {
        "observed_n": observed_total,
        "observed_fraud_n": observed[1],
        "observed_fraud_rate": observed[1] / observed_total if observed_total else None,
        "missing_n": missing_total,
        "missing_fraud_n": missing[1],
        "missing_fraud_rate": missing[1] / missing_total if missing_total else None,
    }
