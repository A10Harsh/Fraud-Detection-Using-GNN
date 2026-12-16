"""Synthetic feature-contract, inventory and access-control tests."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import polars as pl
import pytest

from fraud_detection.errors import DataValidationError
from fraud_detection.features.contracts import (
    FeatureContractError,
    approved_feature_names,
    experimental_feature_names,
    load_contract,
    reconcile_training_schema,
    validate_contract,
)
from fraud_detection.features.inventory import build_inventory, training_source


def definition(name: str = "TransactionAmt") -> dict:
    """Build one complete unapproved synthetic definition."""
    return {
        "name": name,
        "source_columns": [name],
        "semantic_roles": ["continuous_numeric"],
        "feature_kind": "raw",
        "applicable_models": ["xgboost", "hgnn", "agaep_hgnn"],
        "prediction_time_availability": "unknown",
        "availability_evidence": (
            "Training column exists; scoring availability unverified."
        ),
        "transformation_candidate": None,
        "missing_value_policy_candidate": None,
        "unknown_value_policy_candidate": None,
        "leakage_risk": "medium",
        "decision_status": "unresolved",
        "decision_justification": "Synthetic candidate for contract validation.",
        "required_validation": ["prediction_time_availability"],
        "validation_evidence": {},
        "approval_reference": None,
        "exclusion_reason": None,
        "entity_type": None,
        "entity_interpretation": None,
        "historical_cutoff": None,
        "uses_target_statistics": False,
        "experimental_eligibility": "conditional",
        "experimental_assumption": (
            "Offline only; assume transaction-time observation; "
            "verify serving availability."
        ),
    }


def payload(*entries: dict) -> dict:
    """Place definitions in the expected YAML structure."""
    return {"version": 1, "defaults": {}, "features": list(entries)}


def test_valid_multi_role_contract_and_unknown_availability() -> None:
    feature = definition("card1")
    feature.update(
        semantic_roles=["nominal_categorical", "graph_entity"],
        feature_kind="entity",
        entity_type="card1",
        entity_interpretation="Shared card attribute, not a person ID.",
        decision_status="proposed",
    )
    result = validate_contract(payload(feature))
    assert result[0].semantic_roles == ("nominal_categorical", "graph_entity")
    assert result[0].prediction_time_availability == "unknown"
    assert approved_feature_names(result, "hgnn") == ()
    assert experimental_feature_names(result, "hgnn") == ("card1",)


def test_repository_offline_eligibility_is_separate_from_approval() -> None:
    root = Path(__file__).resolve().parents[1]
    definitions = load_contract(root / "configs/features/feature_contract.yaml")
    assert len(definitions) == 435
    assert (
        sum(item.experimental_eligibility == "conditional" for item in definitions)
        == 432
    )
    assert {
        item.name for item in definitions if item.experimental_eligibility == "excluded"
    } == {"TransactionID", "isFraud"}
    assert {
        item.name
        for item in definitions
        if item.experimental_eligibility == "context_only"
    } == {"TransactionDT"}
    assert all(
        len(experimental_feature_names(definitions, model)) == 432
        for model in ("xgboost", "hgnn", "agaep_hgnn")
    )
    assert all(
        approved_feature_names(definitions, model) == ()
        for model in ("xgboost", "hgnn", "agaep_hgnn")
    )


def test_conditional_offline_use_needs_assumption_and_safe_role() -> None:
    candidate = definition("V13")
    candidate["semantic_roles"] = ["anonymized_numeric", "unknown"]
    assert (
        validate_contract(payload(candidate))[0].experimental_eligibility
        == "conditional"
    )
    candidate["experimental_assumption"] = None
    with pytest.raises(FeatureContractError, match="needs an assumption"):
        validate_contract(payload(candidate))
    candidate["experimental_assumption"] = "Offline only."
    candidate["prediction_time_availability"] = "unavailable"
    candidate["applicable_models"] = []
    with pytest.raises(FeatureContractError, match="needs an assumption"):
        validate_contract(payload(candidate))


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        (
            "semantic_roles",
            ["continuous_numeric", "invented"],
            "invalid semantic roles",
        ),
        ("decision_status", "accepted", "status must be one of"),
        ("applicable_models", ["new_model"], "unknown model families"),
        ("prediction_time_availability", "maybe", "availability must be one of"),
        (
            "semantic_roles",
            ["continuous_numeric", "continuous_numeric"],
            "duplicate names",
        ),
    ],
)
def test_invalid_enumerations_and_roles(
    field: str, value: object, message: str
) -> None:
    feature = definition()
    feature[field] = value
    with pytest.raises(FeatureContractError, match=message):
        validate_contract(payload(feature))


def test_duplicate_definitions_and_missing_field() -> None:
    feature = definition()
    with pytest.raises(FeatureContractError, match="Duplicate feature definition"):
        validate_contract(payload(feature, deepcopy(feature)))
    del feature["approval_reference"]
    with pytest.raises(FeatureContractError, match="missing.*approval_reference"):
        validate_contract(payload(feature))


def test_duplicate_yaml_mapping_key(tmp_path: Path) -> None:
    path = tmp_path / "contract.yaml"
    path.write_text("version: 1\nversion: 2\ndefaults: {}\nfeatures: []\n")
    with pytest.raises(FeatureContractError, match="Duplicate YAML key"):
        load_contract(path)


@pytest.mark.parametrize("name", ["isFraud", "TransactionID"])
def test_target_and_identifier_cannot_enter_models(name: str) -> None:
    feature = definition(name)
    feature["semantic_roles"] = ["target" if name == "isFraud" else "identifier"]
    with pytest.raises(FeatureContractError, match="cannot enter|cannot be direct"):
        validate_contract(payload(feature))


def test_excluded_reason_and_unknown_availability_block_approval() -> None:
    feature = definition()
    feature.update(decision_status="excluded", applicable_models=[])
    with pytest.raises(FeatureContractError, match="need a reason"):
        validate_contract(payload(feature))
    feature = definition()
    feature.update(decision_status="approved", approval_reference="owner:123")
    with pytest.raises(FeatureContractError, match="approval needs availability"):
        validate_contract(payload(feature))
    feature["prediction_time_availability"] = "available"
    with pytest.raises(FeatureContractError, match="all validation evidence"):
        validate_contract(payload(feature))


def test_explicit_owner_approval_requires_evidence() -> None:
    feature = definition()
    feature.update(
        decision_status="approved",
        prediction_time_availability="available",
        approval_reference="owner:record-123",
        validation_evidence={"prediction_time_availability": "serving-contract:1"},
    )
    approved = validate_contract(payload(feature))
    assert approved_feature_names(approved, "xgboost") == ("TransactionAmt",)
    with pytest.raises(FeatureContractError, match="Unknown model family"):
        approved_feature_names(approved, "unsupported")


def test_unavailable_feature_and_retrospective_target_statistics() -> None:
    feature = definition()
    feature["prediction_time_availability"] = "unavailable"
    with pytest.raises(FeatureContractError, match="unavailable features"):
        validate_contract(payload(feature))
    feature = definition("prior_fraud_rate")
    feature.update(
        source_columns=["card1", "isFraud"],
        feature_kind="historical",
        historical_cutoff="strictly_earlier_transaction_dt",
        uses_target_statistics=True,
    )
    with pytest.raises(FeatureContractError, match="retrospective target statistics"):
        validate_contract(payload(feature))


def test_historical_feature_must_use_strictly_earlier_offsets() -> None:
    feature = definition("velocity")
    feature.update(
        source_columns=["TransactionDT"],
        feature_kind="historical",
        historical_cutoff="same_or_earlier",
    )
    with pytest.raises(FeatureContractError, match="strictly earlier"):
        validate_contract(payload(feature))


def test_typed_entity_namespace_is_unique_and_documented() -> None:
    card = definition("card1")
    card.update(
        semantic_roles=["nominal_categorical", "graph_entity"],
        feature_kind="entity",
        entity_type="card2",
        entity_interpretation="Shared attribute",
    )
    with pytest.raises(FeatureContractError, match="namespace must be card1"):
        validate_contract(payload(card))
    card["entity_type"] = "card1"
    other = definition("some_entity")
    other.update(
        semantic_roles=["graph_entity"],
        feature_kind="entity",
        entity_type="card1",
        entity_interpretation="Shared attribute",
    )
    with pytest.raises(FeatureContractError, match="Duplicate typed entity namespace"):
        validate_contract(payload(card, other))


def test_deterministic_inventory_order_and_schema_coverage() -> None:
    first, second = definition("B"), definition("A")
    definitions = validate_contract(payload(first, second))
    schema = {"A": pl.Float64, "B": pl.Float64}
    profile = {
        "A": {"missing_count": 1, "unique_count": 3},
        "B": {"missing_count": 0, "unique_count": 4},
    }
    inventory = build_inventory(definitions, schema, profile, {}, 4)
    assert inventory["feature_name"].to_list() == ["A", "B"]
    assert inventory["training_cardinality"].to_list() == [2, 4]
    with pytest.raises(FeatureContractError, match="Missing training columns"):
        reconcile_training_schema(definitions, {**schema, "C": pl.Float64})


def test_training_source_rejects_non_split_and_symlink(tmp_path: Path) -> None:
    (tmp_path / "params.yaml").write_text(
        "temporal_split:\n  output_dir: data/validation\n"
    )
    with pytest.raises(DataValidationError, match="splits directory"):
        training_source(tmp_path)
    (tmp_path / "params.yaml").write_text(
        "temporal_split:\n  output_dir: data/splits\n"
    )
    directory = tmp_path / "data/splits"
    directory.mkdir(parents=True)
    pl.DataFrame(
        {
            "TransactionID": [1],
            "TransactionDT": [1],
            "isFraud": [0],
            "identity_available": [False],
        }
    ).write_parquet(directory / "validation.parquet")
    (directory / "train.parquet").symlink_to(directory / "validation.parquet")
    with pytest.raises(DataValidationError, match="train.parquet"):
        training_source(tmp_path)
