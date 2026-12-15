"""Synthetic Phase 2 schema, integrity, artifact, and failure tests."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import polars as pl
import pytest

from fraud_detection.errors import DataValidationError
from fraud_detection.ingestion.pipeline import run
from fraud_detection.ingestion.schema import expected_schema, scan_csv


def write_rows(path: Path, columns: list[str], rows: list[dict[str, object]]) -> None:
    """Write a minimal CSV while retaining the official column order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def fixture_files(
    tmp_path: Path,
    *,
    fraud: int = 1,
    duplicate: bool = False,
    orphan: bool = False,
    missing_identity: bool = False,
) -> Path:
    """Build official-width synthetic train and test CSVs."""
    raw = tmp_path / "raw"
    for split in ("train", "test"):
        transaction_columns = list(expected_schema("transaction", split))
        identity_columns = list(expected_schema("identity", split))
        transactions = [dict.fromkeys(transaction_columns, "") for _ in range(2)]
        for index, row in enumerate(transactions):
            row.update(
                TransactionID=100 + index,
                TransactionDT=10 + index,
                TransactionAmt=12.5,
                ProductCD="W",
            )
            if split == "train":
                row["isFraud"] = fraud if index == 0 else 0
        if duplicate and split == "train":
            transactions[1]["TransactionID"] = 100
        identities = (
            []
            if missing_identity and split == "test"
            else [dict.fromkeys(identity_columns, "")]
        )
        if identities:
            identities[0]["TransactionID"] = 999 if orphan and split == "train" else 100
        write_rows(raw / f"{split}_transaction.csv", transaction_columns, transactions)
        write_rows(raw / f"{split}_identity.csv", identity_columns, identities)
    params = tmp_path / "params.yaml"
    write_rows(
        raw / "sample_submission.csv",
        ["TransactionID", "isFraud"],
        [
            {"TransactionID": 100, "isFraud": 0.5},
            {"TransactionID": 101, "isFraud": 0.5},
        ],
    )
    params.write_text(
        "ingestion:\n"
        f"  raw_dir: {raw}\n"
        f"  interim_dir: {tmp_path / 'interim'}\n"
        "  compression: zstd\n"
        "  compression_level: 3\n"
        "  expected_train_rows: 2\n"
        "  expected_test_rows: 2\n",
        encoding="utf-8",
    )
    return params


def test_parquet_and_metadata(tmp_path: Path) -> None:
    metrics = run(fixture_files(tmp_path))
    assert metrics["splits"]["train"]["merged"]["rows"] == 2
    assert metrics["splits"]["train"]["transaction"]["fraud_count"] == 1
    train = pl.read_parquet(tmp_path / "interim/train_merged.parquet")
    assert dict(
        zip(train["TransactionID"], train["identity_available"], strict=True)
    ) == {
        100: True,
        101: False,
    }
    assert dict(zip(train["TransactionID"], train["isFraud"], strict=True)) == {
        100: 1,
        101: 0,
    }
    assert (
        json.loads((tmp_path / "interim/ingestion_metrics.json").read_text())[
            "parquet_bytes"
        ]
        > 0
    )
    assert pl.read_parquet(tmp_path / "interim/test_merged.parquet").height == 2


def test_missing_column(tmp_path: Path) -> None:
    params = fixture_files(tmp_path)
    path = tmp_path / "raw/train_transaction.csv"
    rows = list(csv.DictReader(path.open()))
    columns = list(expected_schema("transaction", "train"))
    columns.remove("TransactionAmt")
    write_rows(path, columns, [{key: row[key] for key in columns} for row in rows])
    with pytest.raises(DataValidationError, match="Unexpected.*columns"):
        run(params)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"duplicate": True}, "Duplicate TransactionID"),
        ({"fraud": 2}, "invalid_target"),
        ({"orphan": True}, "orphan TransactionID"),
    ],
)
def test_critical_failures(
    tmp_path: Path, kwargs: dict[str, bool | int], message: str
) -> None:
    with pytest.raises(DataValidationError, match=message):
        run(fixture_files(tmp_path, **kwargs))
    assert not (tmp_path / "interim/train_merged.parquet").exists()


def test_missing_identity_records(tmp_path: Path) -> None:
    params = fixture_files(tmp_path, missing_identity=True)
    metrics = run(params)
    assert metrics["splits"]["test"]["merged"]["identity_available_rows"] == 0
    assert pl.read_parquet(tmp_path / "interim/test_merged.parquet")[
        "identity_available"
    ].to_list() == [False, False]


def test_schema_types_and_unchanged_reproduction(tmp_path: Path) -> None:
    params = fixture_files(tmp_path)
    frame = scan_csv(tmp_path / "raw/train_transaction.csv", "transaction", "train")
    assert frame.collect_schema()["TransactionID"] == pl.Int64
    first = run(params)
    second = run(params)
    assert first["sources"] == second["sources"]
    assert first["parquet_bytes"] == second["parquet_bytes"]
