"""Data contracts and integrity checks for chronological split artifacts."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import polars as pl

from fraud_detection.errors import DataValidationError

REQUIRED = {
    "TransactionID",
    "TransactionDT",
    "isFraud",
    "identity_available",
}
SPLITS = ("train", "validation", "test")


def summarize(frame: pl.LazyFrame) -> dict[str, int]:
    """Compute bounded aggregate integrity and label statistics."""
    row = (
        frame.select(
            pl.len().alias("rows"),
            pl.col("TransactionID").n_unique().alias("unique_ids"),
            pl.col("TransactionID").null_count().alias("null_ids"),
            pl.col("TransactionDT").null_count().alias("null_dt"),
            pl.col("isFraud").null_count().alias("null_target"),
            pl.col("identity_available").null_count().alias("null_identity"),
            (~pl.col("isFraud").is_in([0, 1])).sum().alias("invalid_target"),
            pl.col("isFraud").sum().alias("fraud"),
            pl.col("TransactionDT").min().alias("min_dt"),
            pl.col("TransactionDT").max().alias("max_dt"),
            pl.col("identity_available").sum().alias("identity_available"),
        )
        .collect(engine="streaming")
        .row(0, named=True)
    )
    if not row["rows"]:
        raise DataValidationError("A chronological split is empty")
    for name in ("null_ids", "null_dt", "null_target", "null_identity"):
        if row[name]:
            raise DataValidationError(f"Mandatory field has nulls: {name}={row[name]}")
    if row["rows"] != row["unique_ids"]:
        raise DataValidationError("Duplicate TransactionID in source or split")
    if row["invalid_target"]:
        raise DataValidationError("Non-binary isFraud values in source or split")
    return {name: int(value) for name, value in row.items() if value is not None}


def validate_schema(frame: pl.LazyFrame) -> dict[str, pl.DataType]:
    """Require all split keys and their expected data types."""
    schema = dict(frame.collect_schema())
    if missing := REQUIRED - schema.keys():
        raise DataValidationError(f"Missing required split columns: {sorted(missing)}")
    expected = {
        "TransactionID": pl.Int64,
        "TransactionDT": pl.Int64,
        "isFraud": pl.Int8,
        "identity_available": pl.Boolean,
    }
    for name, dtype in expected.items():
        if schema[name] != dtype:
            raise DataValidationError(
                f"Invalid {name} type: expected {dtype}, got {schema[name]}"
            )
    return schema


def validate_integrity(
    source: Mapping[str, int],
    outputs: Mapping[str, dict[str, int]],
    frames: Mapping[str, pl.LazyFrame],
    source_schema: dict[str, pl.DataType],
) -> None:
    """Block omissions, overlaps, schema drift, class loss, and time leakage."""
    if sum(outputs[name]["rows"] for name in SPLITS) != source["rows"]:
        raise DataValidationError("Split row counts do not cover the source")
    if sum(outputs[name]["fraud"] for name in SPLITS) != source["fraud"]:
        raise DataValidationError("Split fraud counts do not reconcile")
    if (
        sum(outputs[name]["identity_available"] for name in SPLITS)
        != source["identity_available"]
    ):
        raise DataValidationError("Split identity availability does not reconcile")
    for name in SPLITS:
        if validate_schema(frames[name]) != source_schema:
            raise DataValidationError(f"{name} split schema differs from source")
        if not 0 < outputs[name]["fraud"] < outputs[name]["rows"]:
            raise DataValidationError(
                f"{name} split does not contain both target classes"
            )
    for earlier, later in zip(SPLITS[:-1], SPLITS[1:], strict=True):
        if outputs[earlier]["max_dt"] >= outputs[later]["min_dt"]:
            raise DataValidationError(
                f"Chronological overlap between {earlier} and {later}"
            )
    all_ids = pl.concat([frames[name].select("TransactionID") for name in SPLITS])
    unique_ids = (
        all_ids.select(pl.col("TransactionID").n_unique())
        .collect(engine="streaming")
        .item()
    )
    if unique_ids != source["rows"]:
        raise DataValidationError("TransactionID overlap or incomplete source coverage")


def split_metadata(summary: Mapping[str, int], source_rows: int) -> dict[str, Any]:
    """Convert aggregate counts into controlled split metadata."""
    rows = summary["rows"]
    return {
        "transaction_count": rows,
        "fraud_count": summary["fraud"],
        "legitimate_count": rows - summary["fraud"],
        "fraud_prevalence": summary["fraud"] / rows,
        "min_transaction_dt": summary["min_dt"],
        "max_transaction_dt": summary["max_dt"],
        "relative_duration": summary["max_dt"] - summary["min_dt"],
        "actual_proportion": rows / source_rows,
        "identity_availability_rate": summary["identity_available"] / rows,
    }
