"""Validate explicit, unapproved Phase 4 feature definitions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from fraud_detection.errors import DataValidationError

SEMANTIC_ROLES = frozenset(
    {
        "identifier",
        "target",
        "temporal",
        "continuous_numeric",
        "discrete_numeric",
        "nominal_categorical",
        "ordinal_candidate",
        "graph_entity",
        "anonymized_numeric",
        "unknown",
    }
)
FEATURE_KINDS = frozenset(
    {"raw", "derived", "historical", "metadata", "target", "entity"}
)
MODEL_FAMILIES = frozenset({"xgboost", "hgnn", "agaep_hgnn"})
EXPERIMENTAL_ELIGIBILITY = frozenset({"conditional", "context_only", "excluded"})
AVAILABILITY = frozenset({"available", "unavailable", "unknown"})
DECISION_STATUSES = frozenset({"proposed", "approved", "excluded", "unresolved"})
LEAKAGE_RISKS = frozenset({"low", "medium", "high", "prohibited"})
STRICT_PRIOR_CUTOFF = "strictly_earlier_transaction_dt"
ENTITY_TYPES = {
    **{f"card{i}": f"card{i}" for i in range(1, 7)},
    "addr1": "addr1",
    "addr2": "addr2",
    "P_emaildomain": "p_email",
    "R_emaildomain": "r_email",
    "DeviceInfo": "device",
    "DeviceType": "devtype",
    "id_30": "os",
    "id_31": "browser",
}
REQUIRED_FIELDS = frozenset(
    {
        "name",
        "source_columns",
        "semantic_roles",
        "feature_kind",
        "applicable_models",
        "prediction_time_availability",
        "availability_evidence",
        "transformation_candidate",
        "missing_value_policy_candidate",
        "unknown_value_policy_candidate",
        "leakage_risk",
        "decision_status",
        "decision_justification",
        "required_validation",
        "validation_evidence",
        "approval_reference",
        "exclusion_reason",
        "entity_type",
        "entity_interpretation",
        "historical_cutoff",
        "uses_target_statistics",
        "experimental_eligibility",
        "experimental_assumption",
    }
)


class FeatureContractError(DataValidationError):
    """Raised when feature definitions violate the contract."""


@dataclass(frozen=True)
class FeatureContract:
    """A validated feature definition; applicability never implies approval."""

    name: str
    source_columns: tuple[str, ...]
    semantic_roles: tuple[str, ...]
    feature_kind: str
    applicable_models: tuple[str, ...]
    prediction_time_availability: str
    availability_evidence: str
    transformation_candidate: str | None
    missing_value_policy_candidate: str | None
    unknown_value_policy_candidate: str | None
    leakage_risk: str
    decision_status: str
    decision_justification: str
    required_validation: tuple[str, ...]
    validation_evidence: dict[str, str]
    approval_reference: str | None
    exclusion_reason: str | None
    entity_type: str | None
    entity_interpretation: str | None
    historical_cutoff: str | None
    uses_target_statistics: bool
    experimental_eligibility: str
    experimental_assumption: str | None


class _UniqueKeyLoader(yaml.SafeLoader):
    """Reject silent YAML key replacement."""


def _unique_mapping(loader: _UniqueKeyLoader, node: yaml.MappingNode) -> dict:
    mapping: dict = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node)
        if key in mapping:
            raise FeatureContractError(f"Duplicate YAML key: {key}")
        mapping[key] = loader.construct_object(value_node)
    return mapping


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping
)


def _text(value: object, field: str, *, optional: bool = False) -> str | None:
    if optional and value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise FeatureContractError(f"{field} must be a non-empty string")
    return value.strip()


def _names(value: object, field: str, *, allow_empty: bool = False) -> tuple[str, ...]:
    if not isinstance(value, list) or (not value and not allow_empty):
        raise FeatureContractError(f"{field} must be a list of unique names")
    names = tuple(_text(item, field) for item in value)
    if len(names) != len(set(names)):
        raise FeatureContractError(f"{field} contains duplicate names")
    return names  # type: ignore[return-value]


def _choice(value: object, field: str, choices: frozenset[str]) -> str:
    item = _text(value, field)
    if item not in choices:
        raise FeatureContractError(f"{field} must be one of {sorted(choices)}")
    return item  # type: ignore[return-value]


def _validate_source_identity(
    name: str,
    sources: tuple[str, ...],
    roles: tuple[str, ...],
    kind: str,
    status: str,
    availability: str,
    models: tuple[str, ...],
    experimental: str,
) -> None:
    """Keep targets, identifiers and raw time out of direct model inputs."""
    if kind in {"raw", "entity", "metadata", "target"} and sources != (name,):
        raise FeatureContractError(f"{name}: raw source must be its own column")
    if name == "isFraud" or "target" in roles or kind == "target":
        if (name, roles, kind, status, availability, models) != (
            "isFraud",
            ("target",),
            "target",
            "excluded",
            "unavailable",
            (),
        ):
            raise FeatureContractError("Target labels cannot enter model inputs")
    if name == "TransactionID" or "identifier" in roles:
        if status != "excluded" or models or kind != "metadata":
            raise FeatureContractError(
                "Transaction identifiers cannot be direct inputs"
            )
    if name == "TransactionDT":
        if "temporal" not in roles or kind != "metadata" or models:
            raise FeatureContractError(
                "TransactionDT is relative temporal metadata, not a direct input"
            )
        if experimental != "context_only":
            raise FeatureContractError(
                "TransactionDT is context only for offline history"
            )
    elif experimental == "context_only":
        raise FeatureContractError(f"{name}: only TransactionDT may be context only")


def _validate_eligibility(
    raw: dict[str, Any],
    name: str,
    roles: tuple[str, ...],
    availability: str,
    status: str,
    models: tuple[str, ...],
    experimental: str,
    assumption: str | None,
    leakage: str,
) -> None:
    """Require an explicit offline assumption and exclude prohibited sources."""
    if availability == "unavailable" and models:
        raise FeatureContractError(
            f"{name}: unavailable features cannot apply to models"
        )
    if status == "excluded" and (not raw["exclusion_reason"] or models):
        raise FeatureContractError(
            f"{name}: excluded features need a reason and no models"
        )
    if raw["uses_target_statistics"] and status != "excluded":
        raise FeatureContractError(
            f"{name}: retrospective target statistics are prohibited"
        )
    if experimental == "conditional":
        if (
            not assumption
            or not models
            or status == "excluded"
            or availability == "unavailable"
            or leakage == "prohibited"
            or "identifier" in roles
            or "target" in roles
            or "temporal" in roles
            or raw["uses_target_statistics"]
        ):
            raise FeatureContractError(
                f"{name}: conditional offline eligibility needs an assumption "
                "and safe source role"
            )
    elif experimental == "excluded" and (models or not raw["exclusion_reason"]):
        raise FeatureContractError(
            f"{name}: experimental exclusion needs a reason and no models"
        )
    elif experimental == "context_only" and (models or not assumption):
        raise FeatureContractError(
            "TransactionDT context needs a temporal assumption and no direct models"
        )


def _validate_entity_and_approval(
    raw: dict[str, Any],
    name: str,
    roles: tuple[str, ...],
    kind: str,
    availability: str,
    status: str,
    models: tuple[str, ...],
    leakage: str,
    validations: tuple[str, ...],
    evidence: dict[str, str],
) -> None:
    """Check historical cutoffs, entity namespaces and production evidence."""
    if kind == "historical" and raw["historical_cutoff"] != STRICT_PRIOR_CUTOFF:
        raise FeatureContractError(
            f"{name}: historical inputs require strictly earlier TransactionDT"
        )
    entity_type = raw["entity_type"]
    if "graph_entity" in roles:
        if kind != "entity" or not entity_type or not raw["entity_interpretation"]:
            raise FeatureContractError(
                f"{name}: typed graph entity contract is incomplete"
            )
        if name in ENTITY_TYPES and entity_type != ENTITY_TYPES[name]:
            raise FeatureContractError(
                f"{name}: entity namespace must be {ENTITY_TYPES[name]}"
            )
    elif entity_type is not None:
        raise FeatureContractError(f"{name}: entity_type needs graph_entity role")
    if status == "approved":
        if (
            availability != "available"
            or "unknown" in roles
            or not models
            or not raw["approval_reference"]
            or leakage == "prohibited"
            or set(validations) - evidence.keys()
            or not validations
        ):
            raise FeatureContractError(
                f"{name}: approval needs availability, owner reference "
                "and all validation evidence"
            )


def _definition(raw: dict[str, Any]) -> FeatureContract:
    missing = REQUIRED_FIELDS - raw.keys()
    extra = raw.keys() - REQUIRED_FIELDS
    if missing or extra:
        raise FeatureContractError(
            f"Feature {raw.get('name', '<unnamed>')}: missing {sorted(missing)}; "
            f"unexpected {sorted(extra)}"
        )
    name = _text(raw["name"], "name")
    sources = _names(raw["source_columns"], f"{name}.source_columns")
    roles = _names(raw["semantic_roles"], f"{name}.semantic_roles")
    if unknown := set(roles) - SEMANTIC_ROLES:
        raise FeatureContractError(f"{name}: invalid semantic roles {sorted(unknown)}")
    kind = _choice(raw["feature_kind"], f"{name}.feature_kind", FEATURE_KINDS)
    models = _names(
        raw["applicable_models"], f"{name}.applicable_models", allow_empty=True
    )
    if unknown := set(models) - MODEL_FAMILIES:
        raise FeatureContractError(f"{name}: unknown model families {sorted(unknown)}")
    availability = _choice(
        raw["prediction_time_availability"], f"{name}.availability", AVAILABILITY
    )
    status = _choice(raw["decision_status"], f"{name}.status", DECISION_STATUSES)
    experimental = _choice(
        raw["experimental_eligibility"],
        f"{name}.experimental_eligibility",
        EXPERIMENTAL_ELIGIBILITY,
    )
    assumption = _text(
        raw["experimental_assumption"], f"{name}.experimental_assumption", optional=True
    )
    leakage = _choice(raw["leakage_risk"], f"{name}.leakage_risk", LEAKAGE_RISKS)
    validations = _names(
        raw["required_validation"], f"{name}.required_validation", allow_empty=True
    )
    evidence = raw["validation_evidence"]
    if not isinstance(evidence, dict) or any(
        not isinstance(key, str) or not isinstance(value, str) or not value.strip()
        for key, value in evidence.items()
    ):
        raise FeatureContractError(
            f"{name}: validation_evidence must map names to references"
        )
    for field in (
        "transformation_candidate",
        "missing_value_policy_candidate",
        "unknown_value_policy_candidate",
        "approval_reference",
        "exclusion_reason",
        "entity_type",
        "entity_interpretation",
        "historical_cutoff",
    ):
        _text(raw[field], f"{name}.{field}", optional=True)
    if not isinstance(raw["uses_target_statistics"], bool):
        raise FeatureContractError(f"{name}: uses_target_statistics must be Boolean")
    _validate_source_identity(
        name, sources, roles, kind, status, availability, models, experimental
    )
    _validate_eligibility(
        raw,
        name,
        roles,
        availability,
        status,
        models,
        experimental,
        assumption,
        leakage,
    )
    _validate_entity_and_approval(
        raw,
        name,
        roles,
        kind,
        availability,
        status,
        models,
        leakage,
        validations,
        evidence,
    )
    entity_type = raw["entity_type"]
    return FeatureContract(
        name=name,  # type: ignore[arg-type]
        source_columns=sources,
        semantic_roles=roles,
        feature_kind=kind,
        applicable_models=models,
        prediction_time_availability=availability,
        availability_evidence=_text(
            raw["availability_evidence"], f"{name}.availability_evidence"
        ),  # type: ignore[arg-type]
        transformation_candidate=raw["transformation_candidate"],
        missing_value_policy_candidate=raw["missing_value_policy_candidate"],
        unknown_value_policy_candidate=raw["unknown_value_policy_candidate"],
        leakage_risk=leakage,
        decision_status=status,
        decision_justification=_text(
            raw["decision_justification"], f"{name}.decision_justification"
        ),  # type: ignore[arg-type]
        required_validation=validations,
        validation_evidence=evidence,
        approval_reference=raw["approval_reference"],
        exclusion_reason=raw["exclusion_reason"],
        entity_type=entity_type,
        entity_interpretation=raw["entity_interpretation"],
        historical_cutoff=raw["historical_cutoff"],
        uses_target_statistics=raw["uses_target_statistics"],
        experimental_eligibility=experimental,
        experimental_assumption=assumption,
    )


def validate_contract(payload: object) -> list[FeatureContract]:
    """Expand defaults and enforce every semantic, approval and leakage rule."""
    if not isinstance(payload, dict) or set(payload) != {
        "version",
        "defaults",
        "features",
    }:
        raise FeatureContractError("Contract needs version, defaults and features")
    if payload["version"] != 1 or not isinstance(payload["defaults"], dict):
        raise FeatureContractError("Contract version must be 1 with mapping defaults")
    features = payload["features"]
    if not isinstance(features, list) or not features:
        raise FeatureContractError("Contract features must be a non-empty list")
    definitions: list[FeatureContract] = []
    seen_names: set[str] = set()
    seen_sources: set[str] = set()
    seen_entity_types: set[str] = set()
    for entry in features:
        if not isinstance(entry, dict):
            raise FeatureContractError("Each feature definition must be a mapping")
        definition = _definition({**payload["defaults"], **entry})
        if definition.name in seen_names:
            raise FeatureContractError(
                f"Duplicate feature definition: {definition.name}"
            )
        if definition.feature_kind in {"raw", "entity", "metadata", "target"}:
            source = definition.source_columns[0]
            if source in seen_sources:
                raise FeatureContractError(
                    f"Duplicate training source column: {source}"
                )
            seen_sources.add(source)
        if definition.entity_type:
            if definition.entity_type in seen_entity_types:
                raise FeatureContractError(
                    f"Duplicate typed entity namespace: {definition.entity_type}"
                )
            seen_entity_types.add(definition.entity_type)
        seen_names.add(definition.name)
        definitions.append(definition)
    return definitions


def load_contract(path: Path) -> list[FeatureContract]:
    """Load a YAML contract without accepting duplicate mapping keys."""
    return validate_contract(read_unique_yaml(path))


def read_unique_yaml(path: Path) -> object:
    """Read YAML while rejecting duplicate mapping keys."""
    try:
        payload = yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
    except (OSError, yaml.YAMLError) as exc:
        raise FeatureContractError(f"Cannot load YAML {path}: {exc}") from exc
    return payload


def reconcile_training_schema(
    definitions: list[FeatureContract], schema: dict[str, Any]
) -> None:
    """Require one explicit definition per chronological training column."""
    actual = set(schema)
    defined = {item.name for item in definitions}
    if missing := actual - defined:
        raise FeatureContractError(f"Missing training columns: {sorted(missing)}")
    if extra := defined - actual:
        raise FeatureContractError(
            f"Definitions absent from training schema: {sorted(extra)}"
        )
    if len(definitions) != len(schema):
        raise FeatureContractError("Training schema coverage is not one-to-one")
    expected_entities = set(ENTITY_TYPES) & actual
    defined_entities = {item.name for item in definitions if item.entity_type}
    if defined_entities != expected_entities:
        raise FeatureContractError(
            f"Typed entity coverage mismatch: expected {sorted(expected_entities)}"
        )


def approved_feature_names(
    definitions: list[FeatureContract], model: str
) -> tuple[str, ...]:
    """Expose only explicitly approved, available model inputs."""
    if model not in MODEL_FAMILIES:
        raise FeatureContractError(f"Unknown model family: {model}")
    return tuple(
        item.name
        for item in definitions
        if item.decision_status == "approved"
        and item.prediction_time_availability == "available"
        and model in item.applicable_models
    )


def experimental_feature_names(
    definitions: list[FeatureContract], model: str
) -> tuple[str, ...]:
    """Return conditional offline candidates, never production-approved inputs."""
    if model not in MODEL_FAMILIES:
        raise FeatureContractError(f"Unknown model family: {model}")
    return tuple(
        item.name
        for item in definitions
        if item.experimental_eligibility == "conditional"
        and model in item.applicable_models
    )
