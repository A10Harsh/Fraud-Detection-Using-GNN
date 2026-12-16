"""Synthetic tests for proposed preprocessing, temporal and artifact contracts."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from fraud_detection.features.availability import (
    AvailabilityError,
    assert_strictly_prior,
    offset_batches,
    validate_entity_policy,
    validate_temporal_policy,
)
from fraud_detection.features.contracts import load_contract
from fraud_detection.features.preprocessing import (
    PreprocessingPlanError,
    approval_blockers,
    load_artifact_manifest,
    load_preprocessing_plan,
    model_candidate_names,
    save_artifact_manifest,
    validate_artifact_manifest,
    validate_fit_request,
    validate_preprocessing_plan,
)

ROOT = Path(__file__).resolve().parents[1]
CONTRACTS = load_contract(ROOT / "configs/features/feature_contract.yaml")
CONFIG = yaml.safe_load((ROOT / "configs/features/preprocessing.yaml").read_text())
HASH = "a" * 64


def plan_with_change(section: str, key: str, value: object) -> dict:
    """Clone the proposal and alter one policy field."""
    plan = deepcopy(CONFIG)
    plan[section][key] = value
    return plan


def test_models_and_six_scalar_contracts_are_proposals() -> None:
    plan = load_preprocessing_plan(
        ROOT / "configs/features/preprocessing.yaml", CONTRACTS
    )
    initial = model_candidate_names(plan, "hgnn", variant="initial_six")
    assert len(initial) == 6
    assert sum(plan.candidates[name].output_dimension for name in initial) == 6
    assert model_candidate_names(plan, "agaep_hgnn", variant="initial_six") == initial
    assert len(model_candidate_names(plan, "xgboost")) == 10
    assert all(approval_blockers(plan, CONTRACTS, name) for name in plan.candidates)
    assert "isFraud" not in str(plan.candidates)
    assert "TransactionID" not in str(plan.candidates)
    assert plan.experimental["scope"] == "offline_training_only"
    assert all(
        model["experimental_use"] == "conditional_offline"
        for model in plan.models.values()
    )


def test_offline_plan_rejects_noneligible_source_and_policy_changes() -> None:
    restricted = [
        replace(item, experimental_eligibility="excluded")
        if item.name == "C1"
        else item
        for item in CONTRACTS
    ]
    with pytest.raises(
        PreprocessingPlanError, match="without conditional offline eligibility"
    ):
        validate_preprocessing_plan(CONFIG, restricted)
    plan = deepcopy(CONFIG)
    plan["experimental"]["scope"] = "production"
    with pytest.raises(PreprocessingPlanError, match="Offline experimental policy"):
        validate_preprocessing_plan(plan, CONTRACTS)
    plan = deepcopy(CONFIG)
    plan["models"]["xgboost"]["experimental_use"] = "approved"
    with pytest.raises(PreprocessingPlanError, match="remain proposed"):
        validate_preprocessing_plan(plan, CONTRACTS)


@pytest.mark.parametrize(
    ("section", "key", "value", "message"),
    [
        ("fit", "scope", "validation", "training split hash"),
        ("historical", "time_unit", "seconds", "Historical policy"),
        ("historical", "equal_offset_policy", "row_by_row", "Historical policy"),
        ("historical", "label_history", "allowed", "Historical policy"),
        ("entity", "vocabulary_fit", "train_validation", "train-fitted"),
        ("entity", "unseen_token", "__MISSING__", "must be distinct"),
    ],
)
def test_invalid_fit_temporal_and_entity_policies(
    section: str, key: str, value: object, message: str
) -> None:
    with pytest.raises((PreprocessingPlanError, AvailabilityError), match=message):
        validate_preprocessing_plan(plan_with_change(section, key, value), CONTRACTS)


def test_simultaneous_offsets_share_pre_update_state() -> None:
    batches = offset_batches([10, 10, 11, 11, 14])
    assert [(b.raw_offset, b.row_indices, b.prior_max_offset) for b in batches] == [
        (10, (0, 1), None),
        (11, (2, 3), 10),
        (14, (4,), 11),
    ]
    assert offset_batches([]) == ()
    assert_strictly_prior([10, 11], 14)
    with pytest.raises(AvailabilityError, match="strictly earlier"):
        assert_strictly_prior([10, 11], 11)
    with pytest.raises(AvailabilityError, match="strictly earlier"):
        assert_strictly_prior([15], 14)
    with pytest.raises(AvailabilityError, match="nondecreasing"):
        offset_batches([11, 10])


def test_cold_start_and_entity_namespace_policy() -> None:
    assert validate_temporal_policy(CONFIG["historical"])["cold_start_count"] == "zero"
    assert (
        validate_temporal_policy(CONFIG["historical"])["cold_start_recency"]
        == "missing"
    )
    entity = validate_entity_policy(CONFIG["entity"])
    assert entity["namespace_policy"] == "per_type"
    assert entity["missing_token"] != entity["unseen_token"]
    bad = deepcopy(CONFIG["entity"])
    bad["hub_mitigation_candidates"] = ["unbounded_full_graph"]
    with pytest.raises(AvailabilityError, match="Hub mitigations"):
        validate_entity_policy(bad)


def test_target_identifier_and_direct_time_are_rejected() -> None:
    for source, message in (
        ("isFraud", "prohibited source"),
        ("TransactionID", "prohibited source"),
        ("TransactionDT", "raw time"),
    ):
        plan = deepcopy(CONFIG)
        plan["candidates"]["amount_raw"]["source_columns"] = [source]
        with pytest.raises(PreprocessingPlanError, match=message):
            validate_preprocessing_plan(plan, CONTRACTS)


def test_future_history_and_model_shape_are_rejected() -> None:
    plan = deepcopy(CONFIG)
    plan["candidates"]["txn_velocity_prior"]["history_rule"] = "same_offset_allowed"
    with pytest.raises(PreprocessingPlanError, match="strictly prior"):
        validate_preprocessing_plan(plan, CONTRACTS)
    plan = deepcopy(CONFIG)
    plan["models"]["hgnn"]["initial_six"].pop()
    with pytest.raises(PreprocessingPlanError, match="six non-historical"):
        validate_preprocessing_plan(plan, CONTRACTS)
    plan = deepcopy(CONFIG)
    plan["models"]["xgboost"]["categorical"].append("amount_raw")
    with pytest.raises(PreprocessingPlanError, match="wrong candidate kind"):
        validate_preprocessing_plan(plan, CONTRACTS)
    plan = deepcopy(CONFIG)
    plan["models"]["agaep_hgnn"]["compatible_hgnn_vectors"] = ["expanded"]
    with pytest.raises(PreprocessingPlanError, match="share the HGNN"):
        validate_preprocessing_plan(plan, CONTRACTS)


def test_operation_fit_and_categorical_policies_are_validated() -> None:
    plan = deepcopy(CONFIG)
    plan["candidates"]["c1_robust"]["fit_parameters"] = []
    with pytest.raises(PreprocessingPlanError, match="do not match its operation"):
        validate_preprocessing_plan(plan, CONTRACTS)
    plan = deepcopy(CONFIG)
    plan["candidates"]["product_code"]["unknown_policy"] = "not_applicable"
    with pytest.raises(PreprocessingPlanError, match="explicit missing and unknown"):
        validate_preprocessing_plan(plan, CONTRACTS)


def test_unresolved_sources_cannot_be_marked_approved() -> None:
    plan = deepcopy(CONFIG)
    plan["status"] = "approved"
    with pytest.raises(PreprocessingPlanError, match="remain version 1 proposals"):
        validate_preprocessing_plan(plan, CONTRACTS)
    plan = deepcopy(CONFIG)
    plan["models"]["hgnn"]["status"] = "approved"
    with pytest.raises(PreprocessingPlanError, match="remain proposed"):
        validate_preprocessing_plan(plan, CONTRACTS)


def test_fit_request_requires_train_and_manifest_hash() -> None:
    validate_fit_request("train", HASH, HASH)
    for split, actual in (("validation", HASH), ("test", HASH), ("train", "b" * 64)):
        with pytest.raises(PreprocessingPlanError, match="manifest-matched training"):
            validate_fit_request(split, actual, HASH)


def manifest(kind: str) -> dict:
    """Create metadata only; no fitted values or state are serialized."""
    return {
        "schema_version": 1,
        "kind": kind,
        "training_sha256": HASH,
        "config_sha256": "b" * 64,
        "contract_sha256": "c" * 64,
        "scope": "train_only" if kind == "fitted_parameters" else "sequential",
        "last_raw_offset": None if kind == "fitted_parameters" else 123,
    }


@pytest.mark.parametrize("kind", ["fitted_parameters", "historical_state"])
def test_artifact_manifest_roundtrip_and_separation(tmp_path: Path, kind: str) -> None:
    path = tmp_path / f"{kind}.json"
    source = manifest(kind)
    save_artifact_manifest(path, source)
    assert load_artifact_manifest(path) == source
    invalid = deepcopy(source)
    invalid["scope"] = "sequential" if kind == "fitted_parameters" else "train_only"
    with pytest.raises(PreprocessingPlanError):
        validate_artifact_manifest(invalid)


def test_artifact_manifest_rejects_bad_hash_and_extra_fields() -> None:
    source = manifest("fitted_parameters")
    source["training_sha256"] = "not-a-hash"
    with pytest.raises(PreprocessingPlanError, match="SHA-256"):
        validate_artifact_manifest(source)
    source = manifest("fitted_parameters")
    source["parameters"] = {"median": 1.0}
    with pytest.raises(PreprocessingPlanError, match="schema/version"):
        validate_artifact_manifest(source)
