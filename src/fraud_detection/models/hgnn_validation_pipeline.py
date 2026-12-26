"""Deterministic, training-fitted HGNN validation features and replay inputs."""

from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

import polars as pl

from fraud_detection.eda.access import repository_root, scan_train, scan_validation
from fraud_detection.errors import DataValidationError
from fraud_detection.features.assembly import (
    assemble_model_features,
    load_model_feature_config,
)
from fraud_detection.features.categorical import load_fitted_categorical
from fraud_detection.features.contracts import load_contract
from fraud_detection.features.historical import (
    HistoricalConfig,
    load_historical_config,
    transform_historical,
)
from fraud_detection.features.numerical import load_fitted_numerical
from fraud_detection.features.preprocessing import load_preprocessing_plan
from fraud_detection.graph.architecture import load_graph_architecture
from fraud_detection.splitting.pipeline import sha256


class HGNNValidationError(DataValidationError):
    """Raised when frozen validation features or replay lineage changes."""


def _sources(root: Path) -> tuple[Any, ...]:
    definitions = load_contract(root / "configs/features/feature_contract.yaml")
    plan = load_preprocessing_plan(
        root / "configs/features/preprocessing.yaml", definitions
    )
    specifications = load_model_feature_config(
        root / "configs/features/model_features.yaml", plan
    )
    historical_config = load_historical_config(
        root / "configs/features/historical.yaml", plan, definitions
    )
    split_report = json.loads((root / "data/splits/split_metrics.json").read_text())
    train_hash = split_report["splits"]["train"]["sha256"]
    validation_hash = split_report["splits"]["validation"]["sha256"]
    if (
        sha256(root / "data/splits/train.parquet") != train_hash
        or sha256(root / "data/splits/validation.parquet") != validation_hash
    ):
        raise HGNNValidationError("Chronological split fingerprints changed")
    contract_hash = sha256(root / "configs/features/feature_contract.yaml")
    numerical = load_fitted_numerical(
        root / "artifacts/feature_engineering/numerical/hgnn_fitted.json",
        plan,
        expected_train_sha256=train_hash,
        expected_contract_sha256=contract_hash,
    )
    categorical = load_fitted_categorical(
        root / "artifacts/feature_engineering/categorical/fitted_categories.json",
        plan,
        expected_train_sha256=train_hash,
        expected_contract_sha256=contract_hash,
    )
    return (
        plan,
        specifications,
        historical_config,
        numerical,
        categorical,
        train_hash,
        validation_hash,
    )


def _historical_validation(
    root: Path, historical_config: HistoricalConfig, validation: pl.DataFrame
) -> pl.DataFrame:
    names = [
        "TransactionID",
        "TransactionDT",
        "TransactionAmt",
        *historical_config.entity_columns,
        historical_config.associated_column,
    ]
    training = scan_train(root / "data/splits/train.parquet").select(names).collect()
    train_features, state = transform_historical(training, historical_config)
    recorded = pl.read_parquet(
        root / "artifacts/feature_engineering/historical/historical_features.parquet"
    )
    if not train_features.equals(recorded):
        raise HGNNValidationError("Replayed training history differs from DVC artifact")
    result, _ = transform_historical(validation.select(names), historical_config, state)
    if result["TransactionID"].to_list() != validation["TransactionID"].to_list():
        raise HGNNValidationError("Historical validation row alignment changed")
    tied = validation.select("TransactionDT").with_columns(result["txn_velocity_prior"])
    if (
        tied.group_by("TransactionDT")
        .agg(pl.col("txn_velocity_prior").n_unique().max())["txn_velocity_prior"]
        .max()
        > 1
    ):
        raise HGNNValidationError("Tied validation rows exchanged velocity history")
    return result


def build_validation_artifacts(root: Path) -> dict[str, Any]:
    """Write full validation matrices with strict-prior history and frozen fits."""
    started = time.perf_counter()
    (
        plan,
        specs,
        historical_config,
        numerical,
        categorical,
        train_hash,
        validation_hash,
    ) = _sources(root)
    architecture = load_graph_architecture(root)
    required = {
        "TransactionID",
        "TransactionDT",
        "isFraud",
        *numerical.source_columns,
        *categorical.source_columns,
        *(entity.source_column for entity in architecture.entities),
    }
    validation = (
        scan_validation(root / "data/splits/validation.parquet")
        .select(sorted(required))
        .collect()
        .sort("TransactionDT", "TransactionID")
    )
    if (
        validation.height == 0
        or validation.height
        != json.loads((root / "data/splits/split_metrics.json").read_text())["splits"][
            "validation"
        ]["transaction_count"]
        or validation["TransactionDT"].min()
        <= scan_train(root / "data/splits/train.parquet")
        .select(pl.col("TransactionDT").max())
        .collect()
        .item()
    ):
        raise HGNNValidationError("Validation rows cross the training time boundary")
    historical = _historical_validation(root, historical_config, validation)
    source_columns = sorted(
        set(numerical.source_columns) | set(categorical.source_columns)
    )
    sources = validation.select("TransactionID", *source_columns)
    outputs = {}
    output_dir = root / "artifacts/hgnn/validation"
    output_dir.mkdir(parents=True, exist_ok=True)
    for variant in ("initial", "expanded"):
        spec = specs[f"hgnn_{variant}"]
        assembled = assemble_model_features(
            sources, historical, plan, numerical, categorical, spec
        )
        if (
            assembled.transaction_ids.to_list() != validation["TransactionID"].to_list()
            or tuple(assembled.values.columns)
            != architecture.transaction_vectors[f"hgnn_{variant}"]
        ):
            raise HGNNValidationError(
                f"{variant}: validation feature alignment changed"
            )
        path = output_dir / f"{variant}.parquet"
        assembled.values.write_parquet(path)
        outputs[variant] = {
            "path": str(path.relative_to(root)),
            "sha256": sha256(path),
            "bytes": path.stat().st_size,
            "feature_names": list(spec.candidates),
        }
    replay_columns = [
        "TransactionID",
        "TransactionDT",
        *(entity.source_column for entity in architecture.entities),
    ]
    for name, frame in (
        ("replay", validation.select(replay_columns)),
        ("labels", validation.select("TransactionID", "isFraud")),
    ):
        path = output_dir / f"{name}.parquet"
        frame.write_parquet(path)
        outputs[name] = {
            "path": str(path.relative_to(root)),
            "sha256": sha256(path),
            "bytes": path.stat().st_size,
        }
    manifest = {
        "schema_version": 1,
        "scope": "chronological_validation_only_no_test_data",
        "training_sha256": train_hash,
        "validation_sha256": validation_hash,
        "training_historical_sha256": sha256(
            root
            / "artifacts/feature_engineering/historical/historical_features.parquet"
        ),
        "numerical_fit_sha256": sha256(
            root / "artifacts/feature_engineering/numerical/hgnn_fitted.json"
        ),
        "categorical_fit_sha256": sha256(
            root / "artifacts/feature_engineering/categorical/fitted_categories.json"
        ),
        "historical_config_sha256": sha256(root / "configs/features/historical.yaml"),
        "feature_config_sha256": sha256(root / "configs/features/model_features.yaml"),
        "rows": validation.height,
        "first_offset": int(validation["TransactionDT"].min()),
        "last_offset": int(validation["TransactionDT"].max()),
        "time_rule": "strictly_earlier_raw_TransactionDT_ties_batch_before_update",
        "files": outputs,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    (root / "artifacts/hgnn/validation_run.json").write_text(
        json.dumps(
            {
                "runtime_seconds": round(time.perf_counter() - started, 3),
                "peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024,
                "manifest_sha256": sha256(manifest_path),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    return manifest


def main() -> None:
    manifest = build_validation_artifacts(repository_root(Path.cwd()))
    print(f"Prepared {manifest['rows']} chronological validation rows")


if __name__ == "__main__":
    main()
