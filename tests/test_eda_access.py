"""Notebook data-access checks prevent test artifact use."""

from pathlib import Path

import polars as pl
import pytest

from fraud_detection.eda.access import repository_root, scan_train, scan_validation
from fraud_detection.errors import DataValidationError


def fixture_artifact(path: Path) -> None:
    """Create a tiny labelled Parquet artifact for access tests."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "TransactionID": [1],
            "TransactionDT": [10],
            "isFraud": [0],
            "identity_available": [False],
        }
    ).write_parquet(path)


def test_train_access_and_root_discovery(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").touch()
    (tmp_path / "dvc.yaml").touch()
    path = tmp_path / "data/splits/train.parquet"
    fixture_artifact(path)
    assert repository_root(path.parent) == tmp_path
    assert scan_train(path).collect().height == 1


def test_internal_test_and_alias_rejected(tmp_path: Path) -> None:
    test_path = tmp_path / "data/splits/test.parquet"
    fixture_artifact(test_path)
    with pytest.raises(DataValidationError, match="only data/splits/train"):
        scan_train(test_path)
    alias = tmp_path / "data/splits/train.parquet"
    alias.symlink_to(test_path)
    with pytest.raises(DataValidationError, match="only data/splits/train"):
        scan_train(alias)


def test_missing_schema_rejected(tmp_path: Path) -> None:
    path = tmp_path / "data/splits/train.parquet"
    path.parent.mkdir(parents=True)
    pl.DataFrame({"TransactionID": [1]}).write_parquet(path)
    with pytest.raises(DataValidationError, match="missing columns"):
        scan_train(path)


def test_validation_access_is_narrow(tmp_path: Path) -> None:
    validation = tmp_path / "data/splits/validation.parquet"
    fixture_artifact(validation)
    assert scan_validation(validation).collect().height == 1
    fixture_artifact(tmp_path / "data/splits/train.parquet")
    with pytest.raises(DataValidationError, match="only data/splits/validation"):
        scan_validation(tmp_path / "data/splits/train.parquet")
    internal = tmp_path / "data/splits/test.parquet"
    fixture_artifact(internal)
    with pytest.raises(DataValidationError, match="only data/splits/validation"):
        scan_validation(internal)
