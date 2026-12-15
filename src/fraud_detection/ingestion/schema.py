"""Explicit IEEE-CIS CSV column contracts and lazy scan construction."""

from __future__ import annotations

import csv
from pathlib import Path

import pandera.polars as pa
import polars as pl

from fraud_detection.errors import DataValidationError

TRANSACTION_BASE = (
    "TransactionID",
    "TransactionDT",
    "TransactionAmt",
    "ProductCD",
    *(f"card{i}" for i in range(1, 7)),
    "addr1",
    "addr2",
    "dist1",
    "dist2",
    "P_emaildomain",
    "R_emaildomain",
    *(f"C{i}" for i in range(1, 15)),
    *(f"D{i}" for i in range(1, 16)),
    *(f"M{i}" for i in range(1, 10)),
    *(f"V{i}" for i in range(1, 340)),
)
IDENTITY_BASE = (
    "TransactionID",
    *(f"id_{i:02d}" for i in range(1, 39)),
    "DeviceType",
    "DeviceInfo",
)
TRANSACTION_STRINGS = {
    "ProductCD",
    "card4",
    "card6",
    "P_emaildomain",
    "R_emaildomain",
    *(f"M{i}" for i in range(1, 10)),
}
IDENTITY_NUMERIC = {
    *(f"id_{i:02d}" for i in range(1, 12)),
    "id_13",
    "id_14",
    *(f"id_{i:02d}" for i in range(17, 23)),
    "id_24",
    "id_25",
    "id_26",
}


def expected_schema(kind: str, split: str) -> dict[str, pl.DataType]:
    """Return the complete ordered schema for one official CSV file."""
    if kind == "submission":
        return {"TransactionID": pl.Int64, "isFraud": pl.Float64}
    if kind == "transaction":
        columns = (
            ("TransactionID", "isFraud", *TRANSACTION_BASE[1:])
            if split == "train"
            else TRANSACTION_BASE
        )
        schema = {
            name: (pl.String if name in TRANSACTION_STRINGS else pl.Float64)
            for name in columns
        }
        schema.update(
            TransactionID=pl.Int64, TransactionDT=pl.Int64, TransactionAmt=pl.Float64
        )
        if split == "train":
            schema["isFraud"] = pl.Int8
        return schema
    if kind == "identity":
        columns = (
            IDENTITY_BASE
            if split == "train"
            else tuple(
                name.replace("_", "-") if name.startswith("id_") else name
                for name in IDENTITY_BASE
            )
        )
        return {
            name: (
                pl.Int64
                if name == "TransactionID"
                else pl.Float64
                if name.replace("-", "_") in IDENTITY_NUMERIC
                else pl.String
            )
            for name in columns
        }
    raise ValueError(f"Unknown dataset kind: {kind}")


def scan_csv(path: Path, kind: str, split: str) -> pl.LazyFrame:
    """Reject changed headers before scanning with a complete typed schema."""
    if not path.is_file():
        raise DataValidationError(f"Missing raw dataset: {path}")
    expected = expected_schema(kind, split)
    with path.open(newline="", encoding="utf-8") as stream:
        actual = next(csv.reader(stream), [])
    if actual != list(expected):
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        raise DataValidationError(
            f"Unexpected {path.name} columns or order; missing={missing}, extra={extra}"
        )
    frame = pl.scan_csv(path, schema=expected, try_parse_dates=False)
    # Pandera checks the typed column contract without collecting the full dataset.
    contract = pa.DataFrameSchema(
        {name: pa.Column(dtype, nullable=True) for name, dtype in expected.items()},
        strict=True,
        ordered=True,
    )
    try:
        contract.validate(frame.limit(0).collect())
    except pa.errors.SchemaError as exc:
        raise DataValidationError(
            f"Pandera schema failed for {path.name}: {exc}"
        ) from exc
    return frame
