"""Synthetic CPU checks for Phase 5A XGBoost contracts and local tracking."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import mlflow
import numpy as np
import polars as pl
import pytest
import xgboost as xgb
import yaml

from fraud_detection.features.assembly import (
    AssembledFeatures,
    ModelFeatureConfig,
    load_model_feature_config,
)
from fraud_detection.features.assembly_pipeline import save_assembled
from fraud_detection.features.contracts import load_contract
from fraud_detection.features.preprocessing import load_preprocessing_plan
from fraud_detection.models.xgboost import (
    XGBoostTrainingError,
    load_feature_artifact,
    load_model,
    load_xgboost_config,
    log_training_run,
    make_dmatrix,
    predict_proba,
    save_model,
    train_xgboost,
    training_scale_pos_weight,
)

ROOT = Path(__file__).resolve().parents[1]
DEFINITIONS = load_contract(ROOT / "configs/features/feature_contract.yaml")
PLAN = load_preprocessing_plan(
    ROOT / "configs/features/preprocessing.yaml", DEFINITIONS
)
SPECS = load_model_feature_config(ROOT / "configs/features/model_features.yaml", PLAN)
CONFIG = load_xgboost_config(ROOT / "configs/models/xgboost.yaml")
TRAIN_HASH = "a" * 64


def fixture_features(
    variant: str = "xgboost_baseline", rows: int = 48
) -> tuple[AssembledFeatures, np.ndarray]:
    """Build ordered, typed feature vectors without repository data artifacts."""
    spec = SPECS[variant]
    y = np.array([int(index % 5 == 0) for index in range(rows)], dtype=np.int32)
    values: dict[str, pl.Series] = {}
    for index, name in enumerate(spec.candidates):
        if name in PLAN.models["xgboost"]["categorical"]:
            values[name] = pl.Series(
                name, [3 + (row + index) % 3 for row in range(rows)], dtype=pl.Int32
            )
        else:
            values[name] = pl.Series(
                name,
                [
                    None if row % 11 == 0 else float(row % 7 + index + y[row] * 3)
                    for row in range(rows)
                ],
                dtype=pl.Float64,
            )
    kinds = tuple(
        "c" if name in PLAN.models["xgboost"]["categorical"] else "q"
        for name in spec.candidates
    )
    return AssembledFeatures(
        pl.Series("TransactionID", list(range(100, 100 + rows))),
        pl.DataFrame(values),
        kinds,
        pl.DataFrame({"ProductCD__state": [0] * rows}),
    ), y


def test_runtime_dmatrix_categorical_and_missing() -> None:
    """Native ARM64 CPU DMatrix retains missing numerical and category metadata."""
    assert xgb.__version__.startswith("3.")
    features, labels = fixture_features()
    matrix = make_dmatrix(features, SPECS["xgboost_baseline"], PLAN, labels)
    assert matrix.feature_names == list(SPECS["xgboost_baseline"].candidates)
    assert matrix.feature_types == ["q"] * 5 + ["c"] * 3
    assert matrix.num_row() == len(labels)
    assert np.isnan(features.values["amount_raw"].to_numpy()[0])


def test_config_and_feature_contract_rejections(tmp_path: Path) -> None:
    """Reject changed objective, metadata, alignment and direct leakage inputs."""
    raw = yaml.safe_load((ROOT / "configs/models/xgboost.yaml").read_text())
    raw["params"]["device"] = "cuda"
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(XGBoostTrainingError, match="binary:logistic"):
        load_xgboost_config(path)
    features, _ = fixture_features()
    spec = SPECS["xgboost_baseline"]
    with pytest.raises(XGBoostTrainingError, match="categorical metadata"):
        make_dmatrix(replace(features, feature_types=("q",) * 8), spec, PLAN)
    with pytest.raises(XGBoostTrainingError, match="TransactionID alignment"):
        make_dmatrix(
            replace(features, transaction_ids=pl.Series("TransactionID", [1] * 48)),
            spec,
            PLAN,
        )
    forbidden = ModelFeatureConfig(
        "xgboost_baseline", "xgboost", (*spec.candidates[:-1], "isFraud")
    )
    with pytest.raises(XGBoostTrainingError, match="alignment ID"):
        make_dmatrix(features, forbidden, PLAN)


def test_class_weight_and_cpu_training_roundtrip(tmp_path: Path) -> None:
    """Train both modes, predict probabilities and preserve JSON model outputs."""
    features, labels = fixture_features("xgboost_expanded")
    spec = SPECS["xgboost_expanded"]
    assert training_scale_pos_weight(labels) == pytest.approx(38 / 10)
    with pytest.raises(XGBoostTrainingError, match="both training classes"):
        training_scale_pos_weight([0, 0])
    with pytest.raises(XGBoostTrainingError, match="requires binary:logistic"):
        train_xgboost(
            features,
            labels,
            spec,
            PLAN,
            replace(CONFIG, params={**CONFIG.params, "device": "cuda"}),
        )
    plain = train_xgboost(features, labels, spec, PLAN, CONFIG)
    weighted = train_xgboost(features, labels, spec, PLAN, CONFIG, class_weighted=True)
    assert plain.scale_pos_weight is None
    assert weighted.scale_pos_weight == pytest.approx(38 / 10)
    assert plain.booster.save_config().find('"device":"cpu"') >= 0
    predictions = predict_proba(weighted.booster, features, spec, PLAN)
    assert np.isfinite(predictions).all()
    assert ((predictions >= 0) & (predictions <= 1)).all()
    model_path = tmp_path / "model.json"
    save_model(weighted.booster, model_path)
    restored = load_model(model_path, spec, PLAN)
    np.testing.assert_array_equal(
        predictions, predict_proba(restored, features, spec, PLAN)
    )
    repeat = train_xgboost(features, labels, spec, PLAN, CONFIG, class_weighted=True)
    np.testing.assert_array_equal(
        predictions, predict_proba(repeat.booster, features, spec, PLAN)
    )
    with pytest.raises(XGBoostTrainingError, match="separate validation"):
        train_xgboost(
            features, labels, spec, PLAN, replace(CONFIG, early_stopping_rounds=3)
        )
    stopped = train_xgboost(
        features,
        labels,
        spec,
        PLAN,
        replace(CONFIG, early_stopping_rounds=3),
        validation=(features, labels),
    )
    assert len(predict_proba(stopped.booster, features, spec, PLAN)) == len(labels)
    assert set(stopped.evaluation_history) == {"train", "validation"}
    assert stopped.booster.best_iteration < len(
        stopped.evaluation_history["validation"]["logloss"]
    )
    stopped_path = tmp_path / "stopped.json"
    save_model(stopped.booster, stopped_path)
    np.testing.assert_array_equal(
        predict_proba(stopped.booster, features, spec, PLAN),
        predict_proba(load_model(stopped_path, spec, PLAN), features, spec, PLAN),
    )


def test_artifact_provenance_and_local_mlflow(tmp_path: Path) -> None:
    """Reject tampered artifacts and verify local SQL experiment evidence."""
    features, labels = fixture_features()
    spec = SPECS["xgboost_baseline"]
    alignment = tmp_path / "transaction_ids.parquet"
    pl.DataFrame({"TransactionID": features.transaction_ids}).write_parquet(alignment)
    alignment_hash = hashlib.sha256(alignment.read_bytes()).hexdigest()
    schema = save_assembled(
        tmp_path,
        features,
        spec,
        {
            "training_sha256": TRAIN_HASH,
            "contract_sha256": "b" * 64,
            "configuration_sha256": "c" * 64,
            "alignment_sha256": alignment_hash,
        },
    )
    loaded, loaded_schema = load_feature_artifact(
        tmp_path,
        spec,
        PLAN,
        expected_training_sha256=TRAIN_HASH,
        expected_contract_sha256="b" * 64,
        expected_configuration_sha256="c" * 64,
    )
    assert loaded.values.equals(features.values)
    with pytest.raises(XGBoostTrainingError, match="provenance"):
        load_feature_artifact(
            tmp_path,
            spec,
            PLAN,
            expected_training_sha256="d" * 64,
            expected_contract_sha256="b" * 64,
            expected_configuration_sha256="c" * 64,
        )
    result = train_xgboost(loaded, labels, spec, PLAN, CONFIG)
    model_path = tmp_path / "model.json"
    save_model(result.booster, model_path)
    tracking_db = tmp_path / "mlflow.db"
    run_id = log_training_run(
        result,
        CONFIG,
        loaded_schema,
        model_path,
        tracking_db,
        {
            "synthetic_accuracy": float(
                np.mean(
                    (predict_proba(result.booster, loaded, spec, PLAN) >= 0.5) == labels
                )
            )
        },
        git_commit="synthetic-test-commit",
    )
    client = mlflow.tracking.MlflowClient(tracking_uri=f"sqlite:///{tracking_db}")
    run = client.get_run(run_id)
    assert client.get_experiment(run.info.experiment_id).artifact_location.startswith(
        tmp_path.as_uri()
    )
    assert run.data.params["seed"] == str(CONFIG.seed)
    assert run.data.metrics["training_runtime_seconds"] >= 0
    assert run.data.tags["git_commit"] == "synthetic-test-commit"
    assert {item.path for item in client.list_artifacts(run_id)} >= {
        "feature_schema.json",
        "xgboost_config.json",
        "model",
    }
    schema_path = tmp_path / f"{spec.name}_schema.json"
    schema_path.write_text(json.dumps({**schema, "matrix_sha256": "0" * 64}))
    with pytest.raises(XGBoostTrainingError, match="checksum"):
        load_feature_artifact(
            tmp_path,
            spec,
            PLAN,
            expected_training_sha256=TRAIN_HASH,
            expected_contract_sha256="b" * 64,
            expected_configuration_sha256="c" * 64,
        )
