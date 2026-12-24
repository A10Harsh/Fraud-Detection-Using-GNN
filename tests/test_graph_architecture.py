"""Synthetic Phase 6A schema, mapping and time-availability checks."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from fraud_detection.features.assembly import (
    FeatureAssemblyError,
    ModelFeatureConfig,
    load_model_feature_config,
    validate_model_feature_config,
)
from fraud_detection.features.availability import AvailabilityError
from fraud_detection.features.categorical import CategoricalPreprocessingError
from fraud_detection.features.contracts import (
    ENTITY_TYPES,
    FeatureContract,
    load_contract,
)
from fraud_detection.features.preprocessing import load_preprocessing_plan
from fraud_detection.graph.architecture import (
    GraphArchitecture,
    GraphArchitectureError,
    load_graph_architecture,
    normalize_entity,
    require_prior_graph_context,
    validate_graph_architecture,
)

ROOT = Path(__file__).resolve().parents[1]
DEFINITIONS = load_contract(ROOT / "configs/features/feature_contract.yaml")
PLAN = load_preprocessing_plan(
    ROOT / "configs/features/preprocessing.yaml", DEFINITIONS
)
SPECS = load_model_feature_config(ROOT / "configs/features/model_features.yaml", PLAN)
RAW = yaml.safe_load((ROOT / "configs/graph/architecture.yaml").read_text())


def validate(
    raw: object,
    definitions: list[FeatureContract] = DEFINITIONS,
    specs: dict[str, ModelFeatureConfig] = SPECS,
) -> GraphArchitecture:
    return validate_graph_architecture(
        raw,
        definitions,
        specs,
        entity_policy=PLAN.entity,
        historical_policy=PLAN.historical,
    )


def test_exact_pyg_schema_and_existing_vectors() -> None:
    schema = load_graph_architecture(ROOT)
    assert len(schema.node_types) == 15
    assert schema.node_types == ("txn", *RAW["entities"])
    assert len(schema.edge_types) == 28
    assert len(set(schema.edge_types)) == 28
    assert all(len(edge_type) == 3 for edge_type in schema.edge_types)
    for entity in schema.entities:
        assert ("txn", f"has_{entity.node_type}", entity.node_type) in schema.edge_types
        assert (
            entity.node_type,
            f"rev_has_{entity.node_type}",
            "txn",
        ) in schema.edge_types
        assert ENTITY_TYPES[entity.source_column] == entity.node_type
    assert (
        schema.transaction_vectors["hgnn_initial"] == SPECS["hgnn_initial"].candidates
    )
    assert (
        schema.transaction_vectors["hgnn_expanded"] == SPECS["hgnn_expanded"].candidates
    )
    assert (
        schema.transaction_vectors["hgnn_initial"]
        == schema.transaction_vectors["agaep_hgnn_initial"]
    )
    assert (
        schema.transaction_vectors["hgnn_expanded"]
        == schema.transaction_vectors["agaep_hgnn_expanded"]
    )
    assert len(schema.transaction_vectors["hgnn_initial"]) == 6
    assert len(schema.transaction_vectors["hgnn_expanded"]) == 10
    assert not {"TransactionID", "TransactionDT", "isFraud"}.intersection(
        name for names in schema.transaction_vectors.values() for name in names
    )


def test_normalization_keeps_namespaces_and_skips_missing_values() -> None:
    entities = {item.node_type: item for item in validate(RAW).entities}
    assert normalize_entity(42.0, entities["card1"]) == "i:42"
    assert normalize_entity(42.0, entities["addr1"]) == "i:42"
    assert entities["card1"].node_type != entities["addr1"].node_type
    assert normalize_entity("A ", entities["p_email"]) == "s:A "
    assert normalize_entity("A", entities["r_email"]) == "s:A"
    assert normalize_entity(None, entities["card1"]) is None
    assert normalize_entity(float("nan"), entities["card1"]) is None
    assert normalize_entity("", entities["device"]) is None
    with pytest.raises(CategoricalPreprocessingError, match="fractional"):
        normalize_entity(1.5, entities["card1"])
    with pytest.raises(CategoricalPreprocessingError, match="mixed value types"):
        normalize_entity(42, entities["device"])


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("vocabulary", "fit", "train_validation"),
        ("vocabulary", "missing", "shared_missing_node"),
        ("vocabulary", "unseen", "shared_unknown_node"),
        ("vocabulary", "order", "first_seen"),
        ("vocabulary", "namespace", "global"),
        ("vocabulary", "index_base", 1),
        ("temporal", "ties", "row_by_row"),
        ("temporal", "context", "earlier_or_equal"),
        ("temporal", "message_passing", "full_graph"),
        ("temporal", "labels", "included"),
    ],
)
def test_unsafe_graph_policies_rejected(
    section: str, field: str, value: str | int
) -> None:
    raw = deepcopy(RAW)
    raw[section][field] = value
    with pytest.raises(GraphArchitectureError, match="policy changed"):
        validate(raw)


def test_source_and_feature_contract_drift_rejected() -> None:
    raw = deepcopy(RAW)
    raw["entities"]["os"]["source"] = "isFraud"
    with pytest.raises(GraphArchitectureError, match="source mapping"):
        validate(raw)
    raw = deepcopy(RAW)
    raw["entities"]["card4"]["kind"] = "integer"
    with pytest.raises(GraphArchitectureError, match="source type"):
        validate(raw)
    raw = deepcopy(RAW)
    del raw["entities"]["browser"]
    with pytest.raises(GraphArchitectureError, match="14 typed"):
        validate(raw)
    definitions = [
        replace(item, experimental_eligibility="excluded")
        if item.name == "card1"
        else item
        for item in DEFINITIONS
    ]
    with pytest.raises(GraphArchitectureError, match="feature contract"):
        validate(RAW, definitions)
    definitions = [item for item in DEFINITIONS if item.name != "card1"]
    with pytest.raises(GraphArchitectureError, match="feature contract"):
        validate(RAW, definitions)


def test_frozen_model_order_rejects_reordered_or_label_input() -> None:
    raw = yaml.safe_load((ROOT / "configs/features/model_features.yaml").read_text())
    candidates = raw["configurations"]["hgnn_initial"]["candidates"]
    candidates[0], candidates[1] = candidates[1], candidates[0]
    with pytest.raises(FeatureAssemblyError, match="candidate order"):
        validate_model_feature_config(raw, PLAN)
    raw = yaml.safe_load((ROOT / "configs/features/model_features.yaml").read_text())
    raw["configurations"]["hgnn_initial"]["candidates"][0] = "isFraud"
    with pytest.raises(FeatureAssemblyError, match="candidate order"):
        validate_model_feature_config(raw, PLAN)


def test_context_rejects_ties_and_future_at_any_hop() -> None:
    require_prior_graph_context(10, [1, 4, 9])
    for offsets in ([9, 10], [1, 11], [10], [12]):
        with pytest.raises(AvailabilityError, match="strictly earlier"):
            require_prior_graph_context(10, offsets)
