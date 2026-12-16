"""Validate proposed model feature plans and artifact metadata without fitting data."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fraud_detection.features.availability import (
    validate_entity_policy,
    validate_temporal_policy,
)
from fraud_detection.features.contracts import (
    MODEL_FAMILIES,
    FeatureContract,
    read_unique_yaml,
)
from fraud_detection.features.preprocessing_candidates import (
    FIT_PARAMETERS as FIT_PARAMETERS,
)
from fraud_detection.features.preprocessing_candidates import KINDS as KINDS
from fraud_detection.features.preprocessing_candidates import (
    MISSING_POLICIES as MISSING_POLICIES,
)
from fraud_detection.features.preprocessing_candidates import (
    OPERATION_FIT_PARAMETERS as OPERATION_FIT_PARAMETERS,
)
from fraud_detection.features.preprocessing_candidates import OPERATIONS as OPERATIONS
from fraud_detection.features.preprocessing_candidates import (
    UNKNOWN_POLICIES as UNKNOWN_POLICIES,
)
from fraud_detection.features.preprocessing_candidates import (
    FeatureCandidate,
    _candidate,
)
from fraud_detection.features.preprocessing_config import (
    PreprocessingPlanError,
    _names,
    _validate_categorical_config,
    _validate_numerical_config,
)

SHA256 = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class PreprocessingPlan:
    """Validated model proposals with separate fitted and sequential policies."""

    candidates: dict[str, FeatureCandidate]
    models: dict[str, dict[str, Any]]
    fit: dict[str, str]
    historical: dict[str, Any]
    entity: dict[str, Any]
    source_contract: str
    experimental: dict[str, Any]
    numerical: dict[str, Any]
    categorical: dict[str, Any]


def _validate_model_sources(
    models: dict[str, dict[str, Any]],
    candidates: dict[str, FeatureCandidate],
    by_source: dict[str, FeatureContract],
    used: set[str],
    initial: tuple[str, ...],
    expanded: tuple[str, ...],
) -> None:
    """Require each candidate source to be proposed for its model family."""
    xgb = models["xgboost"]
    for model, names in (
        (
            "xgboost",
            used & set(xgb["numerical"] + xgb["categorical"] + xgb["historical"]),
        ),
        ("hgnn", set(initial + expanded)),
        ("agaep_hgnn", set(initial + expanded)),
    ):
        for name in names:
            for source in candidates[name].source_columns:
                if source == "TransactionDT" and candidates[name].kind == "historical":
                    continue
                if model not in by_source[source].applicable_models:
                    raise PreprocessingPlanError(
                        f"{name} source {source} is not proposed for {model}"
                    )


def _validate_models(
    models: object,
    candidates: dict[str, FeatureCandidate],
    by_source: dict[str, FeatureContract],
) -> dict[str, dict[str, Any]]:
    """Check proposed model vectors and candidate source applicability."""
    if not isinstance(models, dict) or set(models) != MODEL_FAMILIES:
        raise PreprocessingPlanError("Plan must define XGBoost, HGNN and AGAEP-HGNN")
    xgb = models["xgboost"]
    hgnn = models["hgnn"]
    agaep = models["agaep_hgnn"]
    if not all(
        isinstance(model, dict)
        and model.get("status") == "proposed"
        and model.get("experimental_use") == "conditional_offline"
        for model in models.values()
    ):
        raise PreprocessingPlanError("Model configurations must remain proposed")
    if (
        set(xgb)
        != {"status", "experimental_use", "numerical", "categorical", "historical"}
        or set(hgnn) != {"status", "experimental_use", "initial_six", "expanded"}
        or set(agaep) != {"status", "experimental_use", "compatible_hgnn_vectors"}
    ):
        raise PreprocessingPlanError("Model configuration fields are invalid")
    used: set[str] = set()
    for group, expected_kind in (
        ("numerical", "numerical"),
        ("categorical", "categorical"),
        ("historical", "historical"),
    ):
        names = _names(xgb[group], f"xgboost.{group}")
        if any(
            name not in candidates or candidates[name].kind != expected_kind
            for name in names
        ):
            raise PreprocessingPlanError(
                f"XGBoost {group} references wrong candidate kind"
            )
        used.update(names)
    initial = _names(hgnn["initial_six"], "hgnn.initial_six")
    expanded = _names(hgnn["expanded"], "hgnn.expanded")
    if (
        len(initial) != 6
        or sum(
            candidates[name].output_dimension for name in initial if name in candidates
        )
        != 6
        or any(
            name not in candidates or candidates[name].kind == "historical"
            for name in initial
        )
    ):
        raise PreprocessingPlanError(
            "Initial HGNN proposal must have six non-historical scalar inputs"
        )
    if set(initial) & set(expanded) or any(name not in candidates for name in expanded):
        raise PreprocessingPlanError(
            "Expanded HGNN inputs must be distinct known candidates"
        )
    used.update(initial)
    used.update(expanded)
    if used != set(candidates):
        raise PreprocessingPlanError(
            f"Unused feature candidates: {sorted(set(candidates) - used)}"
        )
    if _names(
        agaep["compatible_hgnn_vectors"], "agaep_hgnn.compatible_hgnn_vectors"
    ) != ("initial_six", "expanded"):
        raise PreprocessingPlanError("AGAEP-HGNN must share the HGNN vector proposals")
    _validate_model_sources(models, candidates, by_source, used, initial, expanded)
    return models


def validate_preprocessing_plan(
    raw: object, definitions: list[FeatureContract]
) -> PreprocessingPlan:
    """Validate proposed model vectors against the Phase 4A-1 contract."""
    if not isinstance(raw, dict) or set(raw) != {
        "version",
        "status",
        "feature_contract",
        "experimental",
        "numerical",
        "categorical",
        "fit",
        "historical",
        "entity",
        "candidates",
        "models",
    }:
        raise PreprocessingPlanError(
            "Preprocessing plan sections are missing or unexpected"
        )
    if raw["version"] != 1 or raw["status"] != "proposed":
        raise PreprocessingPlanError("Phase 4A-2 plans must remain version 1 proposals")
    source_contract = raw["feature_contract"]
    if source_contract != "configs/features/feature_contract.yaml":
        raise PreprocessingPlanError(
            "Plan must reference the validated feature contract"
        )
    experimental = raw["experimental"]
    if (
        not isinstance(experimental, dict)
        or set(experimental)
        != {
            "scope",
            "source_eligibility",
            "production_approval",
            "availability_assumption",
            "leakage_controls",
        }
        or experimental["scope"] != "offline_training_only"
        or experimental["source_eligibility"] != "conditional"
        or experimental["production_approval"] != "independent"
        or not isinstance(experimental["availability_assumption"], str)
        or not experimental["availability_assumption"].strip()
        or experimental["leakage_controls"]
        != [
            "train_only_fit",
            "strictly_prior_history",
            "batch_before_update",
            "no_target_or_identifier",
            "no_raw_time_direct",
            "no_future_graph_context",
        ]
    ):
        raise PreprocessingPlanError("Offline experimental policy is incomplete")
    fit = raw["fit"]
    required_fit = {
        "scope": "train_only",
        "parameter_artifact_kind": "fitted_parameters",
        "required_source_hash": "split_manifest_train_sha256",
    }
    if fit != required_fit:
        raise PreprocessingPlanError(
            "Fitted parameters must use the training split hash only"
        )
    historical = validate_temporal_policy(raw["historical"])
    entity = validate_entity_policy(raw["entity"])
    by_source = {item.name: item for item in definitions}
    candidates_raw = raw["candidates"]
    if not isinstance(candidates_raw, dict) or not candidates_raw:
        raise PreprocessingPlanError("Plan needs named feature candidates")
    candidates = {
        name: _candidate(name, candidate, by_source)
        for name, candidate in candidates_raw.items()
    }
    models = _validate_models(raw["models"], candidates, by_source)
    numerical = _validate_numerical_config(raw["numerical"], candidates, models)
    categorical = _validate_categorical_config(
        raw["categorical"], candidates, models, by_source
    )
    return PreprocessingPlan(
        candidates,
        models,
        fit,
        historical,
        entity,
        source_contract,
        experimental,
        numerical,
        categorical,
    )


def load_preprocessing_plan(
    path: Path, definitions: list[FeatureContract]
) -> PreprocessingPlan:
    """Read and validate a model proposal from YAML without fitting data."""
    return validate_preprocessing_plan(read_unique_yaml(path), definitions)


def model_candidate_names(
    plan: PreprocessingPlan, model: str, *, variant: str | None = None
) -> tuple[str, ...]:
    """Return ordered proposal names, never a fitted feature matrix."""
    if model == "xgboost":
        if variant is not None:
            raise PreprocessingPlanError("XGBoost has no graph vector variant")
        config = plan.models[model]
        return tuple(config["numerical"] + config["categorical"] + config["historical"])
    if model in {"hgnn", "agaep_hgnn"} and variant in {"initial_six", "expanded"}:
        return tuple(plan.models["hgnn"][variant])
    raise PreprocessingPlanError("Select a supported model and graph vector variant")


def approval_blockers(
    plan: PreprocessingPlan, definitions: list[FeatureContract], candidate_name: str
) -> tuple[str, ...]:
    """Explain why a proposal is not a production feature."""
    candidate = plan.candidates[candidate_name]
    by_source = {item.name: item for item in definitions}
    blockers: list[str] = []
    for source in candidate.source_columns:
        if source == "TransactionDT" and candidate.kind == "historical":
            continue
        contract = by_source[source]
        if contract.decision_status != "approved":
            blockers.append(f"{source}: {contract.decision_status}")
        if contract.prediction_time_availability != "available":
            blockers.append(
                f"{source}: availability {contract.prediction_time_availability}"
            )
    if "blocked_until_defined" in (candidate.missing_policy, candidate.unknown_policy):
        blockers.append("missing/unknown policy pending")
    if candidate.kind == "historical":
        blockers.append("historical state and window implementation pending")
    return tuple(blockers)


def validate_fit_request(split: str, actual_sha256: str, train_sha256: str) -> None:
    """Guard future fitting calls against validation/test use or changed train data."""
    if (
        split != "train"
        or not SHA256.fullmatch(actual_sha256)
        or actual_sha256 != train_sha256
    ):
        raise PreprocessingPlanError(
            "Fitted preprocessing requires the manifest-matched training split"
        )


def validate_artifact_manifest(raw: object) -> dict[str, Any]:
    """Schema-check metadata for a fitted-parameter or sequential-state artifact."""
    fields = {
        "schema_version",
        "kind",
        "training_sha256",
        "config_sha256",
        "contract_sha256",
        "scope",
        "last_raw_offset",
    }
    if not isinstance(raw, dict) or set(raw) != fields or raw["schema_version"] != 1:
        raise PreprocessingPlanError("Artifact manifest schema/version is invalid")
    if any(
        not isinstance(raw[key], str) or not SHA256.fullmatch(raw[key])
        for key in ("training_sha256", "config_sha256", "contract_sha256")
    ):
        raise PreprocessingPlanError("Artifact manifest needs SHA-256 provenance")
    if raw["kind"] == "fitted_parameters":
        if raw["scope"] != "train_only" or raw["last_raw_offset"] is not None:
            raise PreprocessingPlanError(
                "Fitted parameters cannot carry historical state"
            )
    elif raw["kind"] == "historical_state":
        offset = raw["last_raw_offset"]
        if raw["scope"] != "sequential" or (
            offset is not None
            and (isinstance(offset, bool) or not isinstance(offset, int))
        ):
            raise PreprocessingPlanError(
                "Historical state needs sequential raw-offset metadata"
            )
    else:
        raise PreprocessingPlanError("Unknown preprocessing artifact kind")
    return raw


def save_artifact_manifest(path: Path, raw: object) -> None:
    """Serialize validated metadata; parameter values and state remain separate."""
    manifest = validate_artifact_manifest(raw)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def load_artifact_manifest(path: Path) -> dict[str, Any]:
    """Read and validate previously serialized artifact metadata."""
    try:
        return validate_artifact_manifest(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError) as exc:
        raise PreprocessingPlanError(
            f"Cannot read preprocessing manifest {path}: {exc}"
        ) from exc
