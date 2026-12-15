"""Synthetic chronological boundary, integrity, and artifact tests."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from fraud_detection.errors import DataValidationError
from fraud_detection.splitting.boundaries import choose_boundaries
from fraud_detection.splitting.pipeline import run
from fraud_detection.splitting.validation import (
    summarize,
    validate_integrity,
    validate_schema,
)


def fixture_source(
    tmp_path: Path,
    *,
    frauds: list[int] | None = None,
    duplicate: bool = False,
    drop_column: str | None = None,
    timestamps: list[int] | None = None,
    proportions: tuple[float, float, float] = (0.7, 0.15, 0.15),
) -> Path:
    """Write shuffled, two-rows-per-time synthetic merged data and params."""
    values = timestamps or [value for dt in range(10) for value in (dt, dt)]
    labels = (
        frauds if frauds is not None else [index % 2 for index in range(len(values))]
    )
    data = {
        "TransactionID": pl.Series(
            [100 + index for index in range(len(values))], dtype=pl.Int64
        ),
        "TransactionDT": pl.Series(values, dtype=pl.Int64),
        "isFraud": pl.Series(labels, dtype=pl.Int8),
        "identity_available": pl.Series(
            [index % 2 == 0 for index in range(len(values))], dtype=pl.Boolean
        ),
        "ProductCD": pl.Series(["W"] * len(values), dtype=pl.String),
    }
    frame = pl.DataFrame(data).reverse()
    if duplicate:
        frame = frame.with_columns(
            pl.when(pl.col("TransactionID") == 100)
            .then(101)
            .otherwise(pl.col("TransactionID"))
            .alias("TransactionID")
        )
    if drop_column:
        frame = frame.drop(drop_column)
    source = tmp_path / "train_merged.parquet"
    frame.write_parquet(source)
    params = tmp_path / "params.yaml"
    params.write_text(
        "temporal_split:\n"
        f"  source: {source}\n"
        f"  output_dir: {tmp_path / 'splits'}\n"
        f"  train_proportion: {proportions[0]}\n"
        f"  validation_proportion: {proportions[1]}\n"
        f"  test_proportion: {proportions[2]}\n"
        "  compression: zstd\n"
        "  compression_level: 3\n",
        encoding="utf-8",
    )
    return params


def test_chronological_split_preserves_all_rows(tmp_path: Path) -> None:
    params = fixture_source(tmp_path)
    metrics = run(params)
    source = pl.read_parquet(tmp_path / "train_merged.parquet")
    outputs = [
        pl.read_parquet(tmp_path / "splits" / f"{name}.parquet")
        for name in ("train", "validation", "test")
    ]
    assert [frame.height for frame in outputs] == [14, 2, 4]
    assert [frame["TransactionDT"].min() for frame in outputs] == [0, 7, 8]
    assert [frame["TransactionDT"].max() for frame in outputs] == [6, 7, 9]
    assert all(
        frame.equals(frame.sort(["TransactionDT", "TransactionID"]))
        for frame in outputs
    )
    assert pl.concat(outputs).sort("TransactionID").equals(source.sort("TransactionID"))
    assert metrics["splits"]["validation"]["fraud_count"] == 1


def test_forced_reproduction_is_deterministic(tmp_path: Path) -> None:
    params = fixture_source(tmp_path)
    first = run(params)
    second = run(params)
    assert {name: first["splits"][name]["sha256"] for name in first["splits"]} == {
        name: second["splits"][name]["sha256"] for name in second["splits"]
    }


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"duplicate": True}, "Duplicate TransactionID"),
        ({"drop_column": "isFraud"}, "Missing required split columns"),
        ({"proportions": (0.8, 0.2, 0.2)}, "sum to 1"),
        ({"frauds": [0] * 20}, "both target classes"),
        ({"timestamps": [0] * 10 + [1] * 10}, "three distinct"),
    ],
)
def test_critical_failures(
    tmp_path: Path, kwargs: dict[str, object], message: str
) -> None:
    with pytest.raises(DataValidationError, match=message):
        run(fixture_source(tmp_path, **kwargs))
    assert not (tmp_path / "splits/train.parquet").exists()


def test_boundary_does_not_inspect_labels(tmp_path: Path) -> None:
    params = fixture_source(tmp_path)
    source = pl.scan_parquet(tmp_path / "train_merged.parquet")
    first = choose_boundaries(source, (0.7, 0.15, 0.15))
    changed = source.with_columns((1 - pl.col("isFraud")).alias("isFraud"))
    assert choose_boundaries(changed, (0.7, 0.15, 0.15)) == first
    assert params.exists()


def test_integrity_detects_overlap_and_schema_change(tmp_path: Path) -> None:
    fixture_source(tmp_path)
    source = pl.scan_parquet(tmp_path / "train_merged.parquet")
    schema = validate_schema(source)
    train = source.filter(pl.col("TransactionDT") <= 6)
    validation = source.filter(pl.col("TransactionDT") == 7)
    test = source.filter(pl.col("TransactionDT") >= 8)
    frames = {"train": train, "validation": validation, "test": test}
    summaries = {name: summarize(frame) for name, frame in frames.items()}
    validate_integrity(summarize(source), summaries, frames, schema)
    frames["validation"] = source.filter(pl.col("TransactionDT") == 6)
    summaries["validation"] = summarize(frames["validation"])
    with pytest.raises(DataValidationError, match="Chronological overlap"):
        validate_integrity(summarize(source), summaries, frames, schema)
    frames["validation"] = validation.with_columns(
        pl.col("ProductCD").cast(pl.Categorical)
    )
    summaries["validation"] = summarize(frames["validation"])
    with pytest.raises(DataValidationError, match="schema differs"):
        validate_integrity(summarize(source), summaries, frames, schema)
    frames["validation"] = validation.with_columns(
        pl.when(pl.col("TransactionID") == 114)
        .then(112)
        .otherwise(pl.col("TransactionID"))
        .alias("TransactionID")
    )
    summaries["validation"] = summarize(frames["validation"])
    with pytest.raises(DataValidationError, match="TransactionID overlap"):
        validate_integrity(summarize(source), summaries, frames, schema)
    frames["validation"] = validation.filter(pl.col("TransactionID") == 114)
    summaries["validation"] = summarize(frames["validation"])
    with pytest.raises(DataValidationError, match="row counts do not cover"):
        validate_integrity(summarize(source), summaries, frames, schema)
