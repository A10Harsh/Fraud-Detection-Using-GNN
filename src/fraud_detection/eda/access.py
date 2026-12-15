"""Resolve the repository and restrict notebook access to approved split artifacts."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from fraud_detection.errors import DataValidationError


def repository_root(start: Path) -> Path:
    """Find the repository from a notebook working directory."""
    for candidate in (start.resolve(), *start.resolve().parents):
        if (candidate / "pyproject.toml").is_file() and (
            candidate / "dvc.yaml"
        ).is_file():
            return candidate
    raise DataValidationError(f"Cannot find repository root from {start}")


def scan_train(path: Path) -> pl.LazyFrame:
    """Open only train.parquet after resolving symlinks and checking its schema."""
    resolved = path.resolve(strict=True)
    if resolved.name != "train.parquet" or resolved.parent.name != "splits":
        raise DataValidationError("Notebook 01 may read only data/splits/train.parquet")
    frame = pl.scan_parquet(resolved)
    required = {"TransactionID", "TransactionDT", "isFraud", "identity_available"}
    if missing := required - set(frame.collect_schema().names()):
        raise DataValidationError(
            f"Training artifact missing columns: {sorted(missing)}"
        )
    return frame


def scan_validation(path: Path) -> pl.LazyFrame:
    """Open only the labelled validation split for predefined population checks."""
    resolved = path.resolve(strict=True)
    if resolved.name != "validation.parquet" or resolved.parent.name != "splits":
        raise DataValidationError(
            "Notebook 09 may read only data/splits/validation.parquet"
        )
    frame = pl.scan_parquet(resolved)
    required = {"TransactionID", "TransactionDT", "isFraud", "identity_available"}
    if missing := required - set(frame.collect_schema().names()):
        raise DataValidationError(
            f"Validation artifact missing columns: {sorted(missing)}"
        )
    return frame
