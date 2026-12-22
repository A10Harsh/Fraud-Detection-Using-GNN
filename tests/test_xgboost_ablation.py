"""Data-free Phase 5C feature subsets and chronological history controls."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from fraud_detection.features.assembly import (
    AssembledFeatures,
    load_model_feature_config,
)
from fraud_detection.features.contracts import load_contract
from fraud_detection.features.historical import (
    load_historical_config,
    transform_historical,
)
from fraud_detection.features.preprocessing import load_preprocessing_plan
from fraud_detection.models.ablation import load_ablation_specs, subset_features
from fraud_detection.models.xgboost import (
    XGBoostTrainingError,
    load_xgboost_config,
    make_dmatrix,
)

ROOT = Path(__file__).resolve().parents[1]
DEFINITIONS = load_contract(ROOT / "configs/features/feature_contract.yaml")
PLAN = load_preprocessing_plan(
    ROOT / "configs/features/preprocessing.yaml", DEFINITIONS
)
SPECS = load_model_feature_config(ROOT / "configs/features/model_features.yaml", PLAN)


def test_declared_ablation_preserves_order_and_types(tmp_path: Path) -> None:
    expanded = SPECS["xgboost_expanded"]
    ablations = load_ablation_specs(
        ROOT / "configs/models/xgboost_ablation.yaml", expanded, PLAN
    )
    assert set(ablations) == {"txn_velocity_prior", "card1_reuse_prior"}
    values = {
        name: pl.Series(name, [3, 4], dtype=pl.Int32)
        if name in PLAN.models["xgboost"]["categorical"]
        else pl.Series(name, [1.0, None], dtype=pl.Float64)
        for name in expanded.candidates
    }
    features = AssembledFeatures(
        pl.Series("TransactionID", [11, 12]),
        pl.DataFrame(values),
        tuple(
            "c" if name in PLAN.models["xgboost"]["categorical"] else "q"
            for name in expanded.candidates
        ),
        pl.DataFrame(),
    )
    for removed, spec in ablations.items():
        subset = subset_features(features, expanded, spec)
        assert removed not in subset.values.columns
        assert subset.values.columns == list(spec.candidates)
        assert make_dmatrix(subset, spec, PLAN).feature_types == list(
            subset.feature_types
        )
    changed = (
        (ROOT / "configs/models/xgboost_ablation.yaml")
        .read_text()
        .replace("card1_reuse_prior", "isFraud")
    )
    path = tmp_path / "invalid.yaml"
    path.write_text(changed)
    with pytest.raises(XGBoostTrainingError, match="history ablations"):
        load_ablation_specs(path, expanded, PLAN)
    with pytest.raises(XGBoostTrainingError, match="preserve expanded feature order"):
        subset_features(
            features,
            expanded,
            ablations["txn_velocity_prior"].__class__(
                "xgboost_without_txn_velocity_prior",
                "xgboost",
                tuple(reversed(ablations["txn_velocity_prior"].candidates)),
            ),
        )


def test_training_state_precedes_validation_ties() -> None:
    config = load_historical_config(
        ROOT / "configs/features/historical.yaml", PLAN, DEFINITIONS
    )
    train = pl.DataFrame(
        {
            "TransactionID": [1, 2],
            "TransactionDT": [5, 5],
            "TransactionAmt": [10.0, 20.0],
            "card1": [100, 100],
            "card2": [200, 200],
            "DeviceType": ["mobile", "mobile"],
        }
    )
    validation = pl.DataFrame(
        {
            "TransactionID": [3, 4, 5],
            "TransactionDT": [6, 6, 7],
            "TransactionAmt": [30.0, 40.0, 50.0],
            "card1": [100, 100, 100],
            "card2": [200, 200, 200],
            "DeviceType": ["mobile"] * 3,
        }
    )
    _, state = transform_historical(train, config)
    history, _ = transform_historical(validation, config, state)
    assert history["card1_reuse_prior"].to_list() == [2, 2, 4]
    assert history["txn_velocity_prior"].to_list() == [2, 2, 4]
    assert load_xgboost_config(ROOT / "configs/models/xgboost.yaml").seed == 42
