"""Frozen validation feature artifact and aligned XGBoost benchmark data."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import polars as pl

from fraud_detection.features.assembly import (
    AssembledFeatures,
    ModelFeatureConfig,
    config_digest,
    load_model_feature_config,
)
from fraud_detection.features.contracts import load_contract, read_unique_yaml
from fraud_detection.features.preprocessing import (
    PreprocessingPlan,
    load_preprocessing_plan,
)
from fraud_detection.models.ablation_data import _expanded_data
from fraud_detection.models.training import BaselineData, load_baseline_data
from fraud_detection.models.xgboost import (
    XGBoostTrainingError,
    load_feature_artifact,
    make_dmatrix,
)
from fraud_detection.splitting.pipeline import sha256

OUTPUT = Path("artifacts/xgboost/benchmark")


def benchmark_configuration(
    root: Path,
) -> tuple[PreprocessingPlan, ModelFeatureConfig, dict[str, Any]]:
    """Require the existing ten-feature experiment and a fixed Phase 5C reference."""
    raw = read_unique_yaml(root / "configs/models/xgboost_benchmark.yaml")
    if (
        not isinstance(raw, dict)
        or set(raw)
        != {
            "version",
            "status",
            "configuration",
            "reference_run_id",
            "reference_validation_ap",
        }
        or raw["version"] != 1
        or raw["status"] != "offline_experimental_benchmark"
        or raw["configuration"] != "xgboost_expanded"
        or raw["reference_run_id"] != "b51309ae8b704a7d8cf3f4de914da0c2"
        or raw["reference_validation_ap"] != 0.3896598104690921
    ):
        raise XGBoostTrainingError("Phase 5F benchmark protocol changed")
    plan = load_preprocessing_plan(
        root / "configs/features/preprocessing.yaml",
        load_contract(root / "configs/features/feature_contract.yaml"),
    )
    configs = load_model_feature_config(
        root / "configs/features/model_features.yaml", plan
    )
    return plan, configs["xgboost_expanded"], raw


def write_validation_features(root: Path) -> dict[str, Any]:
    """Replay strictly prior history once and save deterministic validation features."""
    benchmark_configuration(root)
    baseline, _, validation, _, plan, configs = _expanded_data(root)
    spec = configs["xgboost_expanded"]
    make_dmatrix(validation, spec, plan)
    output = root / OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    path = output / "validation_features.parquet"
    pl.DataFrame({"TransactionID": validation.transaction_ids}).hstack(
        validation.values
    ).write_parquet(path)
    schema = {
        "version": 1,
        "status": "offline_experimental_benchmark",
        "configuration": spec.name,
        "training_sha256": baseline.training_sha256,
        "validation_sha256": baseline.validation_sha256,
        "contract_sha256": sha256(root / "configs/features/feature_contract.yaml"),
        "configuration_sha256": config_digest(configs),
        "benchmark_config_sha256": sha256(
            root / "configs/models/xgboost_benchmark.yaml"
        ),
        "feature_names": list(spec.candidates),
        "feature_types": list(validation.feature_types),
        "feature_dtypes": [str(dtype) for dtype in validation.values.dtypes],
        "rows": validation.values.height,
        "artifact_sha256": sha256(path),
    }
    (output / "validation_schema.json").write_text(
        json.dumps(schema, sort_keys=True, indent=2) + "\n"
    )
    return schema


def load_validation_features(
    root: Path,
    baseline: BaselineData,
    plan: PreprocessingPlan,
    spec: ModelFeatureConfig,
    configuration_sha256: str,
) -> AssembledFeatures:
    """Reject stale hashes, reordered rows, schema drift or target leakage."""
    output = root / OUTPUT
    schema = json.loads((output / "validation_schema.json").read_text())
    path = output / "validation_features.parquet"
    expected = {
        "version": 1,
        "status": "offline_experimental_benchmark",
        "configuration": spec.name,
        "training_sha256": baseline.training_sha256,
        "validation_sha256": baseline.validation_sha256,
        "contract_sha256": sha256(root / "configs/features/feature_contract.yaml"),
        "configuration_sha256": configuration_sha256,
        "benchmark_config_sha256": sha256(
            root / "configs/models/xgboost_benchmark.yaml"
        ),
        "feature_names": list(spec.candidates),
        "feature_types": [
            "c" if name in plan.models["xgboost"]["categorical"] else "q"
            for name in spec.candidates
        ],
        "rows": len(baseline.validation_labels),
        "artifact_sha256": sha256(path),
    }
    if any(schema.get(key) != value for key, value in expected.items()):
        raise XGBoostTrainingError("Validation feature lineage or schema changed")
    frame = pl.read_parquet(path)
    if frame.columns != ["TransactionID", *spec.candidates] or schema.get(
        "feature_dtypes"
    ) != [str(dtype) for dtype in frame.dtypes[1:]]:
        raise XGBoostTrainingError("Validation feature column order or dtypes changed")
    if not frame["TransactionID"].equals(baseline.validation.transaction_ids):
        raise XGBoostTrainingError("Validation TransactionID alignment changed")
    features = AssembledFeatures(
        frame["TransactionID"],
        frame.select(spec.candidates),
        tuple(schema["feature_types"]),
        pl.DataFrame(),
    )
    make_dmatrix(features, spec, plan)
    return features


def load_benchmark_data(
    root: Path,
) -> tuple[BaselineData, PreprocessingPlan, ModelFeatureConfig]:
    """Load DVC train matrix and saved validation matrix without fitting parameters."""
    baseline = load_baseline_data(root)
    plan, spec, _ = benchmark_configuration(root)
    configs = load_model_feature_config(
        root / "configs/features/model_features.yaml", plan
    )
    train, schema = load_feature_artifact(
        root / "artifacts/feature_engineering/model_features",
        spec,
        plan,
        expected_training_sha256=baseline.training_sha256,
        expected_contract_sha256=hashlib.sha256(
            (root / "configs/features/feature_contract.yaml").read_bytes()
        ).hexdigest(),
        expected_configuration_sha256=config_digest(configs),
    )
    if not train.transaction_ids.equals(baseline.train.transaction_ids):
        raise XGBoostTrainingError("Training feature TransactionID alignment changed")
    validation = load_validation_features(
        root, baseline, plan, spec, config_digest(configs)
    )
    return (
        BaselineData(
            train,
            baseline.train_labels,
            validation,
            baseline.validation_labels,
            schema,
            baseline.training_sha256,
            baseline.validation_sha256,
        ),
        plan,
        spec,
    )
