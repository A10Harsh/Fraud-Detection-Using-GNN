"""Synthetic categorical mapping and leakage tests without held-out datasets."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml

from fraud_detection.features.categorical import (
    CategoricalPreprocessingError,
    FittedCategorical,
    fit_categorical,
    load_fitted_categorical,
    normalize_category,
    save_fitted_categorical,
    transform_categorical,
)
from fraud_detection.features.contracts import load_contract
from fraud_detection.features.numerical import fit_numerical, transform_numerical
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


def plan_with(*, minimum: int = 2, normalized: bool = True) -> PreprocessingPlan:
    """Construct a schema-validated small-fixture categorical plan."""
    config = deepcopy(CONFIG)
    config["categorical"]["rare_min_count"] = minimum
    config["categorical"]["frequency"]["normalized"] = normalized
    return validate_preprocessing_plan(config, DEFINITIONS)


def training_frame() -> pl.DataFrame:
    """Include frequent, rare and missing values in every typed namespace."""
    return pl.DataFrame(
        {
            "ProductCD": ["C", "C", "W", "W", "R", None],
            "card1": [1, 1, 2, 2, 3, None],
            "card2": [1, 1, 7, 7, 9, None],
            "addr1": [10, 10, 20, 20, 30, None],
            "P_emaildomain": ["a.org", "a.org", "b.org", "b.org", "c.org", None],
            "R_emaildomain": ["a.org", "a.org", "b.org", "b.org", "c.org", None],
            "DeviceType": ["mobile", "mobile", "desktop", "desktop", "tablet", None],
            "DeviceInfo": ["A", "A", "B", "B", "C", None],
        }
    )


def fit(frame: pl.DataFrame, plan: PreprocessingPlan) -> FittedCategorical:
    """Fit a synthetic train-labelled frame with the required hash guard."""
    return fit_categorical(
        frame,
        plan,
        split="train",
        actual_sha256=HASH,
        manifest_train_sha256=HASH,
        contract_sha256=CONTRACT_HASH,
    )


def test_exact_normalization_and_integer_categories() -> None:
    assert normalize_category("A", "string") == "s:A"
    assert normalize_category(" A", "string") == "s: A"
    assert normalize_category("A ", "string") == "s:A "
    assert normalize_category("", "string") is None
    assert normalize_category("__MISSING__", "string") == "s:__MISSING__"
    assert normalize_category(1, "integer") == "i:1"
    assert normalize_category(1.0, "integer") == "i:1"
    assert normalize_category(float("nan"), "integer") is None
    with pytest.raises(CategoricalPreprocessingError, match="mixed value types"):
        normalize_category("1", "integer")
    with pytest.raises(CategoricalPreprocessingError, match="fractional"):
        normalize_category(1.5, "integer")
    with pytest.raises(CategoricalPreprocessingError, match="Boolean"):
        normalize_category(True, "integer")
    with pytest.raises(CategoricalPreprocessingError, match="mixed value types"):
        normalize_category(1, "string")


def test_deterministic_native_codes_and_reserved_states() -> None:
    plan = plan_with()
    learned = fit(training_frame(), plan)
    assert learned.frequent_indices["ProductCD"] == {"s:C": 3, "s:W": 4}
    assert learned.frequent_indices["card1"] == {"i:1": 3, "i:2": 4}
    assert learned.frequent_indices["card2"] == {"i:1": 3, "i:7": 4}
    native = transform_categorical(
        training_frame(), learned, plan, strategy="native", model="xgboost"
    )
    assert native.values.columns == ["product_code", "card1_code", "device_type_code"]
    assert native.feature_types == ("c", "c", "c")
    assert native.values["product_code"].to_list() == [3, 3, 4, 4, 2, 0]
    assert native.states["ProductCD__state"].to_list() == [3, 3, 4, 4, 2, 0]
    reversed_frame = training_frame().reverse()
    assert fit(reversed_frame, plan).frequent_indices == learned.frequent_indices


def test_frequency_is_global_train_fitted_and_separate_from_state() -> None:
    plan = plan_with()
    learned = fit(training_frame(), plan)
    frequency = transform_categorical(
        training_frame(), learned, plan, strategy="frequency"
    )
    assert frequency.values["ProductCD__frequency"].to_list() == pytest.approx(
        [2 / 6, 2 / 6, 2 / 6, 2 / 6, 1 / 6, 1 / 6]
    )
    assert frequency.feature_types == ("q",) * 8
    assert np.isfinite(frequency.values.to_numpy()).all()
    assert frequency.states["ProductCD__state"].to_list()[-2:] == [2, 0]
    raw_plan = plan_with(normalized=False)
    raw_fit = fit(training_frame(), raw_plan)
    raw_counts = transform_categorical(
        training_frame(), raw_fit, raw_plan, strategy="frequency"
    )
    assert raw_counts.values["ProductCD__frequency"].to_list() == [2, 2, 2, 2, 1, 1]


def test_held_out_unseen_does_not_refit_and_hgnn_indicator_is_scalar() -> None:
    plan = plan_with()
    learned = fit(training_frame(), plan)
    held_out = training_frame().with_columns(
        pl.Series("ProductCD", ["new", "C", "R", None, "W", "new"]),
        pl.Series("card1", [999, 1, 3, None, 2, 999]),
    )
    frequency = transform_categorical(held_out, learned, plan, strategy="frequency")
    assert frequency.states["ProductCD__state"].to_list() == [1, 3, 2, 0, 4, 1]
    assert frequency.values["ProductCD__frequency"].to_list() == pytest.approx(
        [0, 2 / 6, 1 / 6, 1 / 6, 2 / 6, 0]
    )
    indexes = transform_categorical(held_out, learned, plan, strategy="index")
    assert indexes.values["card1__index"].to_list() == [1, 3, 2, 0, 4, 1]
    hgnn = transform_categorical(
        held_out, learned, plan, strategy="hgnn_sixth", model="hgnn"
    )
    agaep = transform_categorical(
        held_out, learned, plan, strategy="hgnn_sixth", model="agaep_hgnn"
    )
    assert hgnn.values.columns == ["product_c_indicator"]
    assert hgnn.values["product_c_indicator"].to_list() == [0, 1, 0, 0, 0, 0]
    assert hgnn.values.equals(agaep.values)
    assert hgnn.states["ProductCD__state"].to_list() == [1, 3, 2, 0, 4, 1]
    assert learned.frequent_indices["ProductCD"] == {"s:C": 3, "s:W": 4}


def test_graph_sixth_joins_numerical_five_for_both_models() -> None:
    plan = plan_with()
    category_frame = training_frame()
    categories = fit(category_frame, plan)
    numerical_frame = pl.DataFrame(
        {
            "TransactionAmt": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "identity_available": [True, False, True, False, True, False],
            "C1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "D1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "V13": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        }
    )
    vectors = []
    for model in ("hgnn", "agaep_hgnn"):
        numerical_fit = fit_numerical(
            numerical_frame,
            plan,
            model,
            split="train",
            actual_sha256=HASH,
            manifest_train_sha256=HASH,
            contract_sha256=CONTRACT_HASH,
        )
        five = transform_numerical(
            numerical_frame, numerical_fit, plan, variant="initial_six"
        )
        sixth = transform_categorical(
            category_frame, categories, plan, strategy="hgnn_sixth", model=model
        )
        vector = five.hstack(sixth.values)
        assert vector.width == 6
        assert vector.columns[-1] == "product_c_indicator"
        assert np.isfinite(vector.to_numpy()).all()
        vectors.append(vector)
    assert vectors[0].equals(vectors[1])


def test_threshold_boundary_and_training_rare_counts() -> None:
    plan = plan_with(minimum=2)
    learned = fit(training_frame(), plan)
    assert "s:C" in learned.frequent_indices["ProductCD"]
    assert "s:R" not in learned.frequent_indices["ProductCD"]
    assert (
        sum(
            count
            for token, count in learned.counts["ProductCD"].items()
            if token not in learned.frequent_indices["ProductCD"]
        )
        == 1
    )
    with pytest.raises(CategoricalPreprocessingError, match="ProductCD=C"):
        fit(training_frame(), plan_with(minimum=3))


def test_serialization_and_corruption_rejection(tmp_path: Path) -> None:
    plan = plan_with()
    learned = fit(training_frame(), plan)
    path = tmp_path / "categorical.json"
    save_fitted_categorical(path, learned, plan)
    loaded = load_fitted_categorical(
        path, plan, expected_train_sha256=HASH, expected_contract_sha256=CONTRACT_HASH
    )
    before = transform_categorical(
        training_frame(), learned, plan, strategy="native", model="xgboost"
    )
    after = transform_categorical(
        training_frame(), loaded, plan, strategy="native", model="xgboost"
    )
    assert before.values.equals(after.values)
    with pytest.raises(CategoricalPreprocessingError, match="hash mismatch"):
        load_fitted_categorical(
            path,
            plan,
            expected_train_sha256="c" * 64,
            expected_contract_sha256=CONTRACT_HASH,
        )
    corrupt = json.loads(path.read_text())
    corrupt["frequent_indices"]["ProductCD"]["s:C"] = 0
    path.write_text(json.dumps(corrupt))
    with pytest.raises(CategoricalPreprocessingError, match="collide"):
        load_fitted_categorical(
            path,
            plan,
            expected_train_sha256=HASH,
            expected_contract_sha256=CONTRACT_HASH,
        )


def test_fit_guard_schema_and_model_strategy_restrictions() -> None:
    plan = plan_with()
    with pytest.raises(PreprocessingPlanError, match="manifest-matched training"):
        fit_categorical(
            training_frame(),
            plan,
            split="validation",
            actual_sha256=HASH,
            manifest_train_sha256=HASH,
            contract_sha256=CONTRACT_HASH,
        )
    with pytest.raises(CategoricalPreprocessingError, match="remove target"):
        fit(training_frame().with_columns(pl.lit(0).alias("isFraud")), plan)
    learned = fit(training_frame(), plan)
    with pytest.raises(CategoricalPreprocessingError, match="XGBoost-only"):
        transform_categorical(
            training_frame(), learned, plan, strategy="native", model="hgnn"
        )
    with pytest.raises(CategoricalPreprocessingError, match="graph model"):
        transform_categorical(
            training_frame(), learned, plan, strategy="hgnn_sixth", model="xgboost"
        )


def test_configuration_rejects_leakage_and_policy_changes() -> None:
    for section, key, value in (
        ("categorical", "rare_min_count", 1),
        ("categorical", "reserved_indices", {"missing": 0, "unknown": 0, "rare": 2}),
        ("categorical", "fit_scope", "train_validation"),
    ):
        config = deepcopy(CONFIG)
        config[section][key] = value
        with pytest.raises(PreprocessingPlanError, match="Categorical fit"):
            validate_preprocessing_plan(config, DEFINITIONS)
    config = deepcopy(CONFIG)
    config["categorical"]["sources"]["isFraud"] = "integer"
    with pytest.raises(PreprocessingPlanError, match="eligible nominal"):
        validate_preprocessing_plan(config, DEFINITIONS)
    config = deepcopy(CONFIG)
    config["categorical"]["models"]["hgnn"]["nonpositive_policy"] = "index_as_float"
    with pytest.raises(PreprocessingPlanError, match="sixth dimension"):
        validate_preprocessing_plan(config, DEFINITIONS)


@pytest.mark.parametrize("normalized", [False, True])
def test_frequency_pools_multiple_rare_categories_without_refitting(
    normalized: bool,
) -> None:
    plan = plan_with(minimum=3, normalized=normalized)
    frame = pl.concat([training_frame(), training_frame().head(2)]).with_columns(
        pl.Series("ProductCD", ["C", "C", "C", "R", "S", "S", None, None])
    )
    learned = fit(frame, plan)
    held_out = frame.with_columns(
        pl.Series("ProductCD", ["R", "S", "new", None, "C", "C", "C", "C"])
    )
    result = transform_categorical(held_out, learned, plan, strategy="frequency")
    divisor = 8 if normalized else 1
    assert result.values["ProductCD__frequency"].to_list() == pytest.approx(
        [value / divisor for value in [3, 3, 0, 2, 3, 3, 3, 3]]
    )
    assert result.states["ProductCD__state"].to_list() == [2, 2, 1, 0, 3, 3, 3, 3]
    assert learned.counts["ProductCD"] == {"s:C": 3, "s:R": 1, "s:S": 2}
