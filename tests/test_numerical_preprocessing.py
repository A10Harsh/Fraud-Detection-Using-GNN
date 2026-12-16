"""Synthetic fit/transform tests without validation or test artifact access."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml

from fraud_detection.features.contracts import load_contract
from fraud_detection.features.numerical import (
    FittedNumerical,
    NumericalPreprocessingError,
    fit_numerical,
    load_fitted_numerical,
    output_columns,
    save_fitted_numerical,
    transform_numerical,
)
from fraud_detection.features.preprocessing import (
    PreprocessingPlan,
    PreprocessingPlanError,
    validate_preprocessing_plan,
)

ROOT = Path(__file__).resolve().parents[1]
DEFINITIONS = load_contract(ROOT / "configs/features/feature_contract.yaml")
CONFIG = yaml.safe_load((ROOT / "configs/features/preprocessing.yaml").read_text())
HASH = "a" * 64
CONTRACT_HASH = "b" * 64


def plan_with(
    *, scaler: str = "robust", all_missing: str = "reject"
) -> PreprocessingPlan:
    """Construct a validated numerical variant from the project configuration."""
    config = deepcopy(CONFIG)
    config["numerical"]["all_missing_policy"] = all_missing
    for model in ("hgnn", "agaep_hgnn"):
        config["numerical"]["models"][model]["scaler"] = scaler
    return validate_preprocessing_plan(config, DEFINITIONS)


def graph_frame() -> pl.DataFrame:
    """Return five numerical graph sources in non-config order."""
    return pl.DataFrame(
        {
            "V13": [None, 2.0, 4.0, 6.0],
            "D1": [1.0, 2.0, 3.0, 4.0],
            "C1": [1.0, 2.0, 3.0, 4.0],
            "identity_available": [True, False, True, False],
            "TransactionAmt": [0.0, 1.0, 3.0, 7.0],
        }
    )


def fitted(
    frame: pl.DataFrame, plan: PreprocessingPlan, model: str = "hgnn"
) -> FittedNumerical:
    """Fit a synthetic, manifest-matched training frame."""
    return fit_numerical(
        frame,
        plan,
        model,
        split="train",
        actual_sha256=HASH,
        manifest_train_sha256=HASH,
        contract_sha256=CONTRACT_HASH,
    )


def test_median_log_robust_and_graph_dimensions() -> None:
    plan = plan_with()
    learned = fitted(graph_frame(), plan)
    assert learned.parameters["V13"]["median"] == 4.0
    assert learned.parameters["V13"]["missing_count"] == 1
    initial = transform_numerical(graph_frame(), learned, plan, variant="initial_six")
    expanded = transform_numerical(graph_frame(), learned, plan, variant="expanded")
    assert initial.shape == (4, 5)  # ProductCD sixth dimension is not encoded here.
    assert expanded.shape == (4, 6)
    assert expanded["V13__missing"].to_list() == [1.0, 0.0, 0.0, 0.0]
    assert np.isclose(initial["amount_log1p"][3], np.log(8))
    assert initial["v13_robust"][0] == 0.0
    assert all(np.isfinite(initial.to_numpy().ravel()))
    assert output_columns(learned, plan, variant="initial_six") == tuple(
        initial.columns
    )
    agaep = fitted(graph_frame(), plan, "agaep_hgnn")
    assert (
        transform_numerical(graph_frame(), agaep, plan, variant="initial_six").columns
        == initial.columns
    )


def test_standard_and_robust_are_alternatives_and_constants_are_safe() -> None:
    frame = graph_frame().with_columns(pl.lit(4.0).alias("C1"))
    robust = plan_with()
    standard = plan_with(scaler="standard")
    robust_fit = fitted(frame, robust)
    standard_fit = fitted(frame, standard)
    assert robust_fit.parameters["C1"]["scale"] == 1.0
    assert standard_fit.parameters["C1"]["scale"] == 1.0
    assert robust_fit.parameters["D1"]["center"] == 2.5
    assert standard_fit.parameters["D1"]["center"] == 2.5
    assert robust_fit.parameters["D1"]["scale"] == 1.5
    assert np.isclose(standard_fit.parameters["D1"]["scale"], np.sqrt(1.25))
    standard_output = transform_numerical(
        frame, standard_fit, standard, variant="initial_six"
    )
    assert "d1_standard" in standard_output.columns
    assert "d1_robust" not in standard_output.columns
    with pytest.raises(NumericalPreprocessingError, match="do not match"):
        transform_numerical(frame, robust_fit, standard, variant="initial_six")


def test_xgboost_preserves_native_missing_and_no_scaling() -> None:
    plan = plan_with()
    frame = graph_frame()
    xgb = frame
    learned = fitted(xgb, plan, "xgboost")
    base = transform_numerical(xgb, learned, plan, variant="numerical_base")
    with_flag = transform_numerical(
        xgb, learned, plan, variant="numerical_with_indicators"
    )
    assert base.shape == (4, 5)
    assert np.isnan(base["v13_raw"][0])
    assert with_flag["V13__missing"].to_list() == [1.0, 0.0, 0.0, 0.0]
    assert base["amount_raw"].to_list() == [0.0, 1.0, 3.0, 7.0]
    assert learned.parameters["V13"]["median"] is None


def test_xgboost_optional_log_amount_is_explicit_alternative() -> None:
    config = deepcopy(CONFIG)
    xgb = config["numerical"]["models"]["xgboost"]
    xgb["candidates"][0] = "amount_log1p"
    xgb["log_sources"] = ["TransactionAmt"]
    plan = validate_preprocessing_plan(config, DEFINITIONS)
    learned = fitted(graph_frame(), plan, "xgboost")
    output = transform_numerical(graph_frame(), learned, plan, variant="numerical_base")
    assert output.columns[0] == "amount_log1p"
    assert np.isclose(output["amount_log1p"][3], np.log(8))
    assert learned.parameters["TransactionAmt"]["center"] == 0.0
    broken = deepcopy(config)
    broken["numerical"]["models"]["xgboost"]["log_sources"] = []
    with pytest.raises(PreprocessingPlanError, match="log sources"):
        validate_preprocessing_plan(broken, DEFINITIONS)


def test_null_nan_infinity_and_all_missing_fallback() -> None:
    frame = graph_frame().with_columns(
        pl.Series("V13", [None, float("nan"), float("inf"), 8.0])
    )
    plan = plan_with()
    learned = fitted(frame, plan)
    assert learned.parameters["V13"]["missing_count"] == 3
    transformed = transform_numerical(frame, learned, plan, variant="expanded")
    assert transformed["V13__missing"].to_list() == [1.0, 1.0, 1.0, 0.0]
    assert np.isfinite(transformed.to_numpy()).all()
    empty = graph_frame().with_columns(pl.lit(None).alias("V13"))
    with pytest.raises(NumericalPreprocessingError, match="entirely missing"):
        fitted(empty, plan)
    fallback = plan_with(all_missing="constant_zero")
    filled = fitted(empty, fallback)
    assert filled.parameters["V13"]["all_missing"] is True
    assert (
        transform_numerical(empty, filled, fallback, variant="expanded")[
            "V13__missing"
        ].to_list()
        == [1.0] * 4
    )
    reject = deepcopy(CONFIG)
    reject["numerical"]["nonfinite_policy"] = "reject"
    reject_plan = validate_preprocessing_plan(reject, DEFINITIONS)
    with pytest.raises(NumericalPreprocessingError, match="nonfinite values"):
        fitted(frame, reject_plan)


def test_log_domain_fit_and_transform_reject_negative_amount() -> None:
    plan = plan_with()
    bad = graph_frame().with_columns(pl.lit(-1.0).alias("TransactionAmt"))
    with pytest.raises(NumericalPreprocessingError, match="nonnegative"):
        fitted(bad, plan)
    learned = fitted(graph_frame(), plan)
    with pytest.raises(NumericalPreprocessingError, match="nonnegative"):
        transform_numerical(bad, learned, plan, variant="initial_six")
    missing = graph_frame().with_columns(pl.lit(None).alias("TransactionAmt"))
    with pytest.raises(NumericalPreprocessingError, match="unexpected missing"):
        fitted(missing, plan)
    with pytest.raises(NumericalPreprocessingError, match="unexpected missing"):
        transform_numerical(missing, learned, plan, variant="initial_six")


def test_fit_guard_schema_and_no_refit() -> None:
    plan = plan_with()
    frame = graph_frame()
    with pytest.raises(PreprocessingPlanError, match="manifest-matched training"):
        fit_numerical(
            frame,
            plan,
            "hgnn",
            split="validation",
            actual_sha256=HASH,
            manifest_train_sha256=HASH,
            contract_sha256=CONTRACT_HASH,
        )
    with pytest.raises(NumericalPreprocessingError, match="remove target"):
        fitted(frame.with_columns(pl.lit(0).alias("isFraud")), plan)
    learned = fitted(frame, plan)
    held_out = frame.with_columns(pl.lit(1000.0).alias("C1"))
    transformed = transform_numerical(held_out, learned, plan, variant="initial_six")
    assert learned.parameters["C1"]["median"] == 2.5
    assert transformed["c1_robust"][0] == (1000.0 - 2.5) / 1.5
    assert learned.parameters["C1"]["median"] == 2.5


def test_artifact_roundtrip_and_provenance(tmp_path: Path) -> None:
    plan = plan_with()
    learned = fitted(graph_frame(), plan)
    path = tmp_path / "fitted.json"
    save_fitted_numerical(path, learned)
    loaded = load_fitted_numerical(
        path, plan, expected_train_sha256=HASH, expected_contract_sha256=CONTRACT_HASH
    )
    assert transform_numerical(
        graph_frame(), loaded, plan, variant="initial_six"
    ).equals(transform_numerical(graph_frame(), learned, plan, variant="initial_six"))
    with pytest.raises(NumericalPreprocessingError, match="provenance"):
        load_fitted_numerical(
            path,
            plan,
            expected_train_sha256="c" * 64,
            expected_contract_sha256=CONTRACT_HASH,
        )
    raw = json.loads(path.read_text())
    raw["parameters"]["C1"]["scale"] = 0
    path.write_text(json.dumps(raw))
    with pytest.raises(NumericalPreprocessingError, match="parameter values invalid"):
        load_fitted_numerical(
            path,
            plan,
            expected_train_sha256=HASH,
            expected_contract_sha256=CONTRACT_HASH,
        )
