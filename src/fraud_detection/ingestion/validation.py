"""Streaming-friendly data quality and join integrity checks."""

from __future__ import annotations

import polars as pl

from fraud_detection.errors import DataValidationError


def profile(frame: pl.LazyFrame, *, kind: str, split: str) -> dict[str, object]:
    """Aggregate quality counts without materializing transaction rows."""
    columns = frame.collect_schema().names()
    required = ["TransactionID"]
    if kind == "transaction":
        required += ["TransactionDT", "TransactionAmt", "ProductCD"]
        if split == "train":
            required.append("isFraud")
    exprs: list[pl.Expr] = [
        pl.len().alias("rows"),
        pl.col("TransactionID").n_unique().alias("unique_ids"),
    ]
    exprs += [pl.col(name).null_count().alias(f"null__{name}") for name in columns]
    if kind == "transaction":
        exprs += [
            (
                pl.col("TransactionAmt").is_nan()
                | pl.col("TransactionAmt").is_infinite()
                | (pl.col("TransactionAmt") < 0)
            )
            .sum()
            .alias("invalid_amount"),
            (pl.col("TransactionDT") < 0).sum().alias("invalid_dt"),
        ]
        if split == "train":
            exprs += [
                (~pl.col("isFraud").is_in([0, 1])).sum().alias("invalid_target"),
                pl.col("isFraud").sum().alias("fraud_count"),
            ]
    row = frame.select(exprs).collect(engine="streaming").row(0, named=True)
    count = int(row["rows"])
    if count == 0 and kind == "transaction":
        raise DataValidationError(f"Empty {split} {kind} dataset")
    if row["unique_ids"] != count:
        raise DataValidationError(
            f"Duplicate TransactionID in {split} {kind}: {count - row['unique_ids']}"
        )
    for name in required:
        if row[f"null__{name}"]:
            raise DataValidationError(
                f"Missing mandatory {name} in {split} {kind}: {row[f'null__{name}']}"
            )
    for metric in ("invalid_amount", "invalid_dt", "invalid_target"):
        if row.get(metric):
            raise DataValidationError(f"{metric} in {split} {kind}: {row[metric]}")
    return {
        "rows": count,
        "columns": len(columns),
        "null_counts": {name: int(row[f"null__{name}"]) for name in columns},
        "fraud_count": int(row["fraud_count"])
        if split == "train" and kind == "transaction"
        else None,
        "warnings": (
            ["identity file has no records"]
            if kind == "identity" and count == 0
            else []
        )
        + [
            f"{name}: {row[f'null__{name}']} missing"
            for name in columns
            if name not in required and row[f"null__{name}"]
        ],
    }


def validate_identity_keys(
    transactions: pl.LazyFrame, identity: pl.LazyFrame, split: str
) -> int:
    """Ensure every identity row belongs to a transaction."""
    orphan_count = (
        identity.select("TransactionID")
        .join(transactions.select("TransactionID"), on="TransactionID", how="anti")
        .select(pl.len())
        .collect(engine="streaming")
        .item()
    )
    if orphan_count:
        raise DataValidationError(
            f"{split} identity has {orphan_count} orphan TransactionID values"
        )
    return int(orphan_count)
