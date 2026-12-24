"""Phase 6A graph schema and guards; this module creates no graph or vocabulary."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from fraud_detection.errors import DataValidationError
from fraud_detection.features.assembly import (
    ModelFeatureConfig,
    load_model_feature_config,
)
from fraud_detection.features.availability import assert_strictly_prior
from fraud_detection.features.categorical import normalize_category
from fraud_detection.features.contracts import (
    ENTITY_TYPES,
    FeatureContract,
    load_contract,
    read_unique_yaml,
)
from fraud_detection.features.preprocessing import load_preprocessing_plan
from fraud_detection.ingestion.schema import expected_schema

EdgeType = tuple[str, str, str]


class GraphArchitectureError(DataValidationError):
    """Raised when a graph proposal conflicts with feature or time contracts."""


@dataclass(frozen=True)
class EntitySource:
    """One typed namespace, its raw source and exact normalization kind."""

    node_type: str
    source_column: str
    kind: str


@dataclass(frozen=True)
class GraphArchitecture:
    """Validated schema suitable for future PyG HeteroData dictionaries."""

    entities: tuple[EntitySource, ...]
    node_types: tuple[str, ...]
    edge_types: tuple[EdgeType, ...]
    transaction_vectors: dict[str, tuple[str, ...]]


def _source_dtype(source: str) -> pl.DataType | None:
    """Reuse the ingestion schema instead of maintaining another type table."""
    transaction = expected_schema("transaction", "train")
    identity = expected_schema("identity", "train")
    return transaction.get(source, identity.get(source))


def _validate_entities(
    raw: object, definitions: list[FeatureContract]
) -> tuple[EntitySource, ...]:
    if not isinstance(raw, dict) or set(raw) != set(ENTITY_TYPES.values()):
        raise GraphArchitectureError("Graph requires exactly the 14 typed entities")
    by_source = {item.name: item for item in definitions}
    sources: list[EntitySource] = []
    for node_type, item in raw.items():
        if not isinstance(item, dict) or set(item) != {"source", "kind"}:
            raise GraphArchitectureError(f"{node_type}: source and kind are required")
        source, kind = item["source"], item["kind"]
        if not isinstance(source, str) or ENTITY_TYPES.get(source) != node_type:
            raise GraphArchitectureError(f"{node_type}: source mapping changed")
        dtype = _source_dtype(source)
        expected_kind = "string" if dtype == pl.String else "integer"
        if dtype not in {pl.String, pl.Float64} or kind != expected_kind:
            raise GraphArchitectureError(f"{node_type}: source type changed")
        contract = by_source.get(source)
        if (
            contract is None
            or contract.source_columns != (source,)
            or contract.entity_type != node_type
            or contract.feature_kind != "entity"
            or "graph_entity" not in contract.semantic_roles
            or contract.experimental_eligibility != "conditional"
            or contract.uses_target_statistics
        ):
            raise GraphArchitectureError(f"{node_type}: feature contract changed")
        sources.append(EntitySource(node_type, source, kind))
    return tuple(sources)


def _validate_vectors(
    specs: dict[str, ModelFeatureConfig],
) -> dict[str, tuple[str, ...]]:
    try:
        vectors = {
            name: specs[name].candidates
            for name in (
                "hgnn_initial",
                "hgnn_expanded",
                "agaep_hgnn_initial",
                "agaep_hgnn_expanded",
            )
        }
    except KeyError as exc:
        raise GraphArchitectureError(f"Missing graph vector: {exc}") from exc
    blocked = {"TransactionID", "TransactionDT", "isFraud"}
    if (
        len(vectors["hgnn_initial"]) != 6
        or len(vectors["hgnn_expanded"]) != 10
        or vectors["hgnn_initial"] != vectors["agaep_hgnn_initial"]
        or vectors["hgnn_expanded"] != vectors["agaep_hgnn_expanded"]
        or any(blocked.intersection(names) for names in vectors.values())
    ):
        raise GraphArchitectureError("Graph transaction vectors changed")
    return vectors


def validate_graph_architecture(
    raw: object,
    definitions: list[FeatureContract],
    specs: dict[str, ModelFeatureConfig],
    *,
    entity_policy: dict,
    historical_policy: dict,
) -> GraphArchitecture:
    """Cross-check the graph proposal against the frozen Phase 4 contracts."""
    if (
        not isinstance(raw, dict)
        or set(raw) != {"version", "status", "entities", "vocabulary", "temporal"}
        or raw["version"] != 1
        or raw["status"] != "proposed"
    ):
        raise GraphArchitectureError("Graph architecture must be a version 1 proposal")
    expected_vocab = {
        "fit": entity_policy["vocabulary_fit"],
        "namespace": entity_policy["namespace_policy"],
        "order": "sorted_normalized_tokens",
        "index_base": 0,
        "missing": "skip_edge",
        "unseen": "skip_edge",
    }
    expected_temporal = {
        "time_column": historical_policy["time_column"],
        "context": historical_policy["observation_rule"],
        "ties": historical_policy["equal_offset_policy"],
        "message_passing": "per_seed_causal_snapshot",
        "labels": "excluded",
    }
    if raw["vocabulary"] != expected_vocab or raw["temporal"] != expected_temporal:
        raise GraphArchitectureError("Graph vocabulary or temporal policy changed")
    entities = _validate_entities(raw["entities"], definitions)
    edges: list[EdgeType] = []
    for entity in entities:
        relation = f"has_{entity.node_type}"
        edges.extend(
            [
                ("txn", relation, entity.node_type),
                (entity.node_type, f"rev_{relation}", "txn"),
            ]
        )
    if len(edges) != 28 or len(set(edges)) != 28:
        raise GraphArchitectureError("Graph needs 14 forward and 14 reverse relations")
    return GraphArchitecture(
        entities,
        ("txn", *(entity.node_type for entity in entities)),
        tuple(edges),
        _validate_vectors(specs),
    )


def load_graph_architecture(root: Path) -> GraphArchitecture:
    """Load the graph proposal with existing contract validators."""
    definitions = load_contract(root / "configs/features/feature_contract.yaml")
    plan = load_preprocessing_plan(
        root / "configs/features/preprocessing.yaml", definitions
    )
    specs = load_model_feature_config(
        root / "configs/features/model_features.yaml", plan
    )
    raw = read_unique_yaml(root / "configs/graph/architecture.yaml")
    return validate_graph_architecture(
        raw,
        definitions,
        specs,
        entity_policy=plan.entity,
        historical_policy=plan.historical,
    )


def normalize_entity(value: object, entity: EntitySource) -> str | None:
    """Return a typed token, or None to indicate no entity edge."""
    return normalize_category(value, entity.kind)


def require_prior_graph_context(
    current_offset: int, context_offsets: Sequence[int]
) -> None:
    """Exclude same-time and future transactions from every message-passing hop."""
    assert_strictly_prior(context_offsets, current_offset)
