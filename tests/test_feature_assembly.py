"""Small CPU fixtures for model-specific feature interfaces and provenance."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import polars as pl
import pytest
import yaml

from fraud_detection.features.assembly import (
    AssembledFeatures,
    FeatureAssemblyError,
    assemble_model_features,
    load_model_feature_config,
    validate_model_feature_config,
)
from fraud_detection.features.assembly_pipeline import save_assembled
from fraud_detection.features.categorical import FittedCategorical, fit_categorical
from fraud_detection.features.contracts import load_contract
from fraud_detection.features.historical import (
    load_historical_config,
    transform_historical,
)
from fraud_detection.features.numerical import FittedNumerical, fit_numerical
from fraud_detection.features.preprocessing import (
    PreprocessingPlanError,
    validate_preprocessing_plan,
)

ROOT = Path(__file__).resolve().parents[1]
HASH = "a" * 64
CONTRACT_HASH = "b" * 64
DEFINITIONS = load_contract(ROOT / "configs/features/feature_contract.yaml")
RAW_PLAN = yaml.safe_load((ROOT / "configs/features/preprocessing.yaml").read_text())
RAW_PLAN["categorical"]["rare_min_count"] = 2
PLAN = validate_preprocessing_plan(RAW_PLAN, DEFINITIONS)
SPECS = load_model_feature_config(ROOT / "configs/features/model_features.yaml", PLAN)
HIST_CONFIG = load_historical_config(
    ROOT / "configs/features/historical.yaml", PLAN, DEFINITIONS
)


def fixture_frame() -> pl.DataFrame:
    """Return source-only rows with missing numerical and categorical values."""
    return pl.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4],
            "TransactionAmt": [10.0, 20.0, 30.0, 40.0],
            "C1": [1.0, 2.0, 3.0, 4.0],
            "D1": [0.0, 1.0, 2.0, 3.0],
            "V13": [1.0, None, 2.0, 3.0],
            "identity_available": [1, 0, 1, 0],
            "ProductCD": ["C", "C", "W", None],
            "card1": [1.0, 1.0, 2.0, 2.0],
            "card2": [3.0, 3.0, 4.0, 4.0],
            "addr1": [1.0, 1.0, 2.0, 2.0],
            "P_emaildomain": ["a", "a", "b", "b"],
            "R_emaildomain": ["a", "a", "b", "b"],
            "DeviceType": ["mobile", "mobile", "desktop", None],
            "DeviceInfo": ["x", "x", "y", "y"],
        }
    )


def fitted_inputs() -> tuple[
    pl.DataFrame, pl.DataFrame, FittedCategorical, dict[str, FittedNumerical]
]:
    """Fit tiny training-only fixtures without reading repository artifacts."""
    frame = fixture_frame()
    cat_sources = tuple(PLAN.categorical["sources"])
    cat = fit_categorical(
        frame.select(cat_sources),
        PLAN,
        split="train",
        actual_sha256=HASH,
        manifest_train_sha256=HASH,
        contract_sha256=CONTRACT_HASH,
    )
    fitted = {}
    for model in ("xgboost", "hgnn", "agaep_hgnn"):
        sources = tuple(
            PLAN.candidates[name].source_columns[0]
            for name in PLAN.numerical["models"][model]["candidates"]
        )
        fitted[model] = fit_numerical(
            frame.select(sources),
            PLAN,
            model,
            split="train",
            actual_sha256=HASH,
            manifest_train_sha256=HASH,
            contract_sha256=CONTRACT_HASH,
        )
    historical_input = frame.select(
        "TransactionID", "TransactionAmt", "card1", "card2", "DeviceType"
    ).insert_column(1, pl.Series("TransactionDT", [1, 1, 2, 3]))
    history, _ = transform_historical(historical_input, HIST_CONFIG)
    return frame, history, cat, fitted


def test_six_proposed_configs_preserve_plan_vectors() -> None:
    assert {name: len(spec.candidates) for name, spec in SPECS.items()} == {
        "xgboost_baseline": 8,
        "xgboost_expanded": 10,
        "hgnn_initial": 6,
        "hgnn_expanded": 10,
        "agaep_hgnn_initial": 6,
        "agaep_hgnn_expanded": 10,
    }
    changed = deepcopy(
        yaml.safe_load((ROOT / "configs/features/model_features.yaml").read_text())
    )
    changed["configurations"]["hgnn_initial"]["candidates"].reverse()
    with pytest.raises(FeatureAssemblyError, match="order"):
        validate_model_feature_config(changed, PLAN)
    changed = deepcopy(
        yaml.safe_load((ROOT / "configs/features/model_features.yaml").read_text())
    )
    changed["status"] = "approved"
    with pytest.raises(FeatureAssemblyError, match="proposal"):
        validate_model_feature_config(changed, PLAN)


def test_alignment_order_types_and_neural_finiteness() -> None:
    frame, history, cat, fitted = fitted_inputs()
    shuffled = history.reverse()
    results = {}
    for name, spec in SPECS.items():
        result = assemble_model_features(
            frame, shuffled, PLAN, fitted[spec.model], cat, spec
        )
        results[name] = result
        assert tuple(result.values.columns) == spec.candidates
        assert result.values.height == frame.height
        assert result.transaction_ids.to_list() == [1, 2, 3, 4]
        assert "TransactionID" not in result.values.columns
        assert "TransactionDT" not in result.values.columns
        assert "isFraud" not in result.values.columns
    assert results["xgboost_baseline"].feature_types == ("q",) * 5 + ("c",) * 3
    assert results["xgboost_expanded"].values["card1_reuse_prior"].to_list() == [
        0.0,
        0.0,
        0.0,
        1.0,
    ]
    assert results["hgnn_expanded"].values["v13_missing_flag"].to_list() == [
        0.0,
        1.0,
        0.0,
        0.0,
    ]
    assert results["hgnn_expanded"].values["device_mobile_indicator"].to_list() == [
        1.0,
        1.0,
        0.0,
        0.0,
    ]
    assert results["hgnn_initial"].values.equals(results["agaep_hgnn_initial"].values)
    assert results["hgnn_expanded"].values.equals(results["agaep_hgnn_expanded"].values)
    assert all(dtype == pl.Float64 for dtype in results["hgnn_expanded"].values.dtypes)


def test_native_missing_sidecar_and_invalid_inputs() -> None:
    frame, history, cat, fitted = fitted_inputs()
    xgb = assemble_model_features(
        frame, history, PLAN, fitted["xgboost"], cat, SPECS["xgboost_baseline"]
    )
    assert (
        xgb.values["v13_raw"].null_count() + xgb.values["v13_raw"].is_nan().sum() == 1
    )
    assert xgb.values["product_code"].dtype == pl.Int32
    graph = assemble_model_features(
        frame, history, PLAN, fitted["hgnn"], cat, SPECS["hgnn_expanded"]
    )
    assert "DeviceType__state" in graph.states.columns
    with pytest.raises(FeatureAssemblyError, match="exclude target/time"):
        assemble_model_features(
            frame.with_columns(isFraud=pl.lit(1)),
            history,
            PLAN,
            fitted["hgnn"],
            cat,
            SPECS["hgnn_initial"],
        )
    with pytest.raises(FeatureAssemblyError, match="duplicate TransactionID"):
        assemble_model_features(
            frame.with_columns(TransactionID=pl.lit(1)),
            history,
            PLAN,
            fitted["hgnn"],
            cat,
            SPECS["hgnn_initial"],
        )
    with pytest.raises(FeatureAssemblyError, match="alignment"):
        assemble_model_features(
            frame,
            history.with_columns(TransactionID=pl.col("TransactionID") + 10),
            PLAN,
            fitted["hgnn"],
            cat,
            SPECS["hgnn_expanded"],
        )


def test_missing_graph_entity_history_keeps_state_outside_matrix() -> None:
    frame, _, cat, fitted = fitted_inputs()
    frame = frame.with_columns(
        pl.when(pl.col("TransactionID") == 3)
        .then(None)
        .otherwise(pl.col("card1"))
        .alias("card1")
    )
    history_input = frame.select(
        "TransactionID", "TransactionAmt", "card1", "card2", "DeviceType"
    ).insert_column(1, pl.Series("TransactionDT", [1, 1, 2, 3]))
    history, _ = transform_historical(history_input, HIST_CONFIG)
    result = assemble_model_features(
        frame, history, PLAN, fitted["hgnn"], cat, SPECS["hgnn_expanded"]
    )
    assert result.values["card1_reuse_prior"].to_list() == [0.0, 0.0, 0.0, 0.0]
    assert result.states["card1_reuse_prior__missing"].to_list() == [0, 0, 1, 0]
    assert "card1" not in result.values.columns


def test_serialization_readback_and_determinism(tmp_path: Path) -> None:
    frame, history, cat, fitted = fitted_inputs()
    spec = SPECS["hgnn_expanded"]
    first = assemble_model_features(frame, history, PLAN, fitted["hgnn"], cat, spec)
    second = assemble_model_features(frame, history, PLAN, fitted["hgnn"], cat, spec)
    assert first.values.equals(second.values)
    schema = save_assembled(tmp_path, first, spec, {"training_sha256": HASH})
    assert schema["feature_names"] == list(spec.candidates)
    assert schema["rows"] == 4
    assert pl.read_parquet(tmp_path / "hgnn_expanded.parquet").equals(first.values)
    bad = AssembledFeatures(
        first.transaction_ids, first.values, first.feature_types, first.states.head(1)
    )
    with pytest.raises(FeatureAssemblyError, match="row counts"):
        save_assembled(tmp_path, bad, spec, {"training_sha256": HASH})


def test_validation_graph_features_reuse_frozen_training_fit() -> None:
    """Phase 7C validation rows may transform but cannot refit statistics."""
    frame, history, categorical, fitted = fitted_inputs()
    numerical = fitted["hgnn"]
    parameters_before = deepcopy(numerical.parameters)
    counts_before = deepcopy(categorical.counts)
    validation = frame.head(1).with_columns(
        pl.lit(100).alias("TransactionID"),
        pl.lit(1e8).alias("TransactionAmt"),
        pl.lit("new_product").alias("ProductCD"),
    )
    result = assemble_model_features(
        validation, history, PLAN, numerical, categorical, SPECS["hgnn_initial"]
    )
    assert result.values.shape == (1, 6)
    assert result.values.select(pl.all().is_finite().all()).row(0) == (True,) * 6
    assert result.transaction_ids.to_list() == [100]
    assert numerical.parameters == parameters_before
    assert categorical.counts == counts_before
    with pytest.raises(PreprocessingPlanError, match="training split"):
        fit_numerical(
            validation.select(numerical.source_columns),
            PLAN,
            "hgnn",
            split="validation",
            actual_sha256=HASH,
            manifest_train_sha256=HASH,
            contract_sha256=CONTRACT_HASH,
        )
