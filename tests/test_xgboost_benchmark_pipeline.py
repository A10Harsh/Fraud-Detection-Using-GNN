"""Data-free contracts for the fixed DVC XGBoost benchmark."""

from __future__ import annotations

import json
from pathlib import Path
from shutil import copyfile

import numpy as np
import polars as pl
import pytest
import yaml

from fraud_detection.features.assembly import (
    AssembledFeatures,
    config_digest,
    load_model_feature_config,
)
from fraud_detection.models.benchmark_data import (
    OUTPUT,
    benchmark_configuration,
    load_validation_features,
)
from fraud_detection.models.benchmark_pipeline import benchmark_training_config
from fraud_detection.models.training import BaselineData
from fraud_detection.models.xgboost import XGBoostTrainingError
from fraud_detection.splitting.pipeline import sha256

ROOT = Path(__file__).resolve().parents[1]


def _configs(root: Path) -> None:
    for name in ("feature_contract", "preprocessing", "model_features"):
        path = root / "configs/features" / f"{name}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        copyfile(ROOT / "configs/features" / f"{name}.yaml", path)
    for name in ("xgboost", "xgboost_baseline", "xgboost_benchmark"):
        path = root / "configs/models" / f"{name}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        copyfile(ROOT / "configs/models" / f"{name}.yaml", path)


def test_benchmark_config_keeps_phase5c_protocol(tmp_path: Path) -> None:
    _configs(tmp_path)
    plan, spec, benchmark = benchmark_configuration(tmp_path)
    assert spec.name == "xgboost_expanded"
    assert len(spec.candidates) == 10
    assert benchmark["reference_validation_ap"] == pytest.approx(0.3896598104690921)
    training = benchmark_training_config(tmp_path)
    assert (
        training.seed,
        training.num_boost_round,
        training.early_stopping_rounds,
    ) == (42, 500, 40)
    assert training.params["eval_metric"] == "aucpr"
    raw = yaml.safe_load(
        (tmp_path / "configs/models/xgboost_benchmark.yaml").read_text()
    )
    raw["reference_validation_ap"] = 0.5
    (tmp_path / "configs/models/xgboost_benchmark.yaml").write_text(yaml.safe_dump(raw))
    with pytest.raises(XGBoostTrainingError, match="protocol"):
        benchmark_configuration(tmp_path)
    assert plan.models["xgboost"]["historical"] == [
        "txn_velocity_prior",
        "card1_reuse_prior",
    ]


def test_validation_feature_artifact_rejects_tampering(tmp_path: Path) -> None:
    _configs(tmp_path)
    plan, spec, _ = benchmark_configuration(tmp_path)
    configs = load_model_feature_config(
        tmp_path / "configs/features/model_features.yaml", plan
    )
    names = list(spec.candidates)
    values = {
        name: pl.Series(name, [3 + index % 2 for index in range(8)], dtype=pl.Int32)
        if name in plan.models["xgboost"]["categorical"]
        else pl.Series(name, [float(index) for index in range(8)], dtype=pl.Float64)
        for name in names
    }
    ids = pl.Series("TransactionID", list(range(100, 108)))
    kinds = tuple(
        "c" if name in plan.models["xgboost"]["categorical"] else "q" for name in names
    )
    features = AssembledFeatures(ids, pl.DataFrame(values), kinds, pl.DataFrame())
    labels = np.array([0, 1] * 4)
    baseline = BaselineData(features, labels, features, labels, {}, "a" * 64, "b" * 64)
    path = tmp_path / OUTPUT / "validation_features.parquet"
    path.parent.mkdir(parents=True)
    pl.DataFrame({"TransactionID": ids}).hstack(features.values).write_parquet(path)
    schema = {
        "version": 1,
        "status": "offline_experimental_benchmark",
        "configuration": spec.name,
        "training_sha256": baseline.training_sha256,
        "validation_sha256": baseline.validation_sha256,
        "contract_sha256": sha256(tmp_path / "configs/features/feature_contract.yaml"),
        "configuration_sha256": config_digest(configs),
        "benchmark_config_sha256": sha256(
            tmp_path / "configs/models/xgboost_benchmark.yaml"
        ),
        "feature_names": names,
        "feature_types": list(kinds),
        "feature_dtypes": [str(dtype) for dtype in features.values.dtypes],
        "rows": 8,
        "artifact_sha256": sha256(path),
    }
    (path.parent / "validation_schema.json").write_text(json.dumps(schema))
    loaded = load_validation_features(
        tmp_path, baseline, plan, spec, config_digest(configs)
    )
    assert loaded.values.equals(features.values)
    schema["feature_types"][-1] = "c"
    (path.parent / "validation_schema.json").write_text(json.dumps(schema))
    with pytest.raises(XGBoostTrainingError, match="schema"):
        load_validation_features(tmp_path, baseline, plan, spec, config_digest(configs))
    schema["feature_types"][-1] = "q"
    (path.parent / "validation_schema.json").write_text(json.dumps(schema))
    changed = pl.read_parquet(path).reverse()
    changed.write_parquet(path)
    schema["artifact_sha256"] = sha256(path)
    (path.parent / "validation_schema.json").write_text(json.dumps(schema))
    with pytest.raises(XGBoostTrainingError, match="alignment"):
        load_validation_features(tmp_path, baseline, plan, spec, config_digest(configs))


def test_dvc_stage_order_and_data_access() -> None:
    stages = yaml.safe_load((ROOT / "dvc.yaml").read_text())["stages"]
    names = list(stages)
    benchmark_names = [
        "xgboost_validation_features",
        "xgboost_benchmark_train",
        "xgboost_benchmark_evaluate",
    ]
    # Later phases append their own stages; preserve this benchmark's exact sequence.
    start = names.index(benchmark_names[0])
    assert names[start : start + len(benchmark_names)] == benchmark_names
    validation, training, evaluation = (stages[name] for name in benchmark_names)
    assert set(validation["outs"]) <= set(training["deps"])
    assert set(training["outs"]) <= set(evaluation["deps"])
    assert "data/splits/train.parquet" in training["deps"]
    assert "data/splits/validation.parquet" in validation["deps"]
    assert not any(
        "data/splits/test" in dep or "data/raw" in dep
        for stage in (validation, training, evaluation)
        for dep in stage["deps"]
    )
    assert "artifacts/xgboost/benchmark/metrics.json" in evaluation["metrics"][0]


def test_benchmark_manifest_checks_model_and_metric_hashes(tmp_path: Path) -> None:
    from fraud_detection.models.benchmark_pipeline import verify_benchmark_manifest

    output = tmp_path / OUTPUT
    output.mkdir(parents=True)
    (output / "model.json").write_text("synthetic model")
    (output / "metrics.json").write_text('{"validation": {"average_precision": 0.5}}')
    record = {
        "feature_names": ["amount_raw"],
        "feature_types": ["q"],
        "feature_dtypes": ["Float64"],
        "training_sha256": "a" * 64,
        "validation_sha256": "b" * 64,
    }
    (output / "training_record.json").write_text(json.dumps(record))
    manifest = {
        "status": "offline_experimental_benchmark",
        "model_path": str(OUTPUT / "model.json"),
        "model_sha256": sha256(output / "model.json"),
        "training_record_sha256": sha256(output / "training_record.json"),
        "metrics_sha256": sha256(output / "metrics.json"),
        **record,
    }
    (output / "manifest.json").write_text(json.dumps(manifest))
    assert verify_benchmark_manifest(tmp_path) == manifest
    (output / "metrics.json").write_text("changed")
    with pytest.raises(XGBoostTrainingError, match="checksum"):
        verify_benchmark_manifest(tmp_path)
