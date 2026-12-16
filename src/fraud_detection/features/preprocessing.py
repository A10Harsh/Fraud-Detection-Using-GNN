"""Validate proposed model feature plans and artifact metadata without fitting data."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fraud_detection.errors import DataValidationError
from fraud_detection.features.availability import (
    validate_entity_policy,
    validate_temporal_policy,
)
from fraud_detection.features.contracts import (
    MODEL_FAMILIES,
    STRICT_PRIOR_CUTOFF,
    FeatureContract,
    read_unique_yaml,
)

KINDS = frozenset({"numerical", "categorical", "historical"})
OPERATIONS = {
    "numerical": frozenset(
        {"log1p", "boolean_cast", "robust_scale", "raw_numeric", "missing_indicator"}
    ),
    "categorical": frozenset({"category_indicator", "categorical_encoding_candidate"}),
    "historical": frozenset({"prior_count", "prior_entity_reuse"}),
}
FIT_PARAMETERS = frozenset(
    {
        "training_median",
        "training_iqr",
        "training_category_support",
        "training_window_definition",
    }
)
OPERATION_FIT_PARAMETERS = {
    "log1p": frozenset(),
    "boolean_cast": frozenset(),
    "robust_scale": frozenset({"training_median", "training_iqr"}),
    "raw_numeric": frozenset(),
    "missing_indicator": frozenset(),
    "category_indicator": frozenset({"training_category_support"}),
    "categorical_encoding_candidate": frozenset({"training_category_support"}),
    "prior_count": frozenset({"training_window_definition"}),
    "prior_entity_reuse": frozenset(),
}
MISSING_POLICIES = frozenset(
    {
        "reject_unexpected",
        "train_median_candidate",
        "blocked_until_defined",
        "separate_missing_candidate",
        "separate_missing_index",
        "binary_zero_with_state_sidecar",
        "not_applicable",
        "cold_start_zero",
        "missing_entity_separate",
    }
)
UNKNOWN_POLICIES = frozenset(
    {
        "not_applicable",
        "blocked_until_defined",
        "separate_unknown_candidate",
        "separate_unknown_index",
        "binary_zero_with_state_sidecar",
        "unseen_entity_separate",
    }
)
SHA256 = re.compile(r"^[0-9a-f]{64}$")


class PreprocessingPlanError(DataValidationError):
    """Raised when a proposed plan could leak data or bypass feature approval."""


@dataclass(frozen=True)
class FeatureCandidate:
    """One named proposal for a scalar output; no transform implementation."""

    name: str
    kind: str
    source_columns: tuple[str, ...]
    operation: str
    formula: str
    output_dimension: int
    fit_parameters: tuple[str, ...]
    missing_policy: str
    unknown_policy: str
    justification: str
    history_rule: str | None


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


def _names(value: object, label: str) -> tuple[str, ...]:
    if (
        not isinstance(value, list)
        or not value
        or any(not isinstance(item, str) or not item for item in value)
    ):
        raise PreprocessingPlanError(f"{label} must be a non-empty list of names")
    if len(value) != len(set(value)):
        raise PreprocessingPlanError(f"{label} contains duplicates")
    return tuple(value)


def _candidate(
    name: str, raw: object, contracts: dict[str, FeatureContract]
) -> FeatureCandidate:
    if not isinstance(raw, dict):
        raise PreprocessingPlanError(f"Candidate {name} must be a mapping")
    fields = {
        "kind",
        "source_columns",
        "operation",
        "formula",
        "output_dimension",
        "fit_parameters",
        "missing_policy",
        "unknown_policy",
        "justification",
    }
    kind = raw.get("kind")
    expected = fields | ({"history_rule"} if kind == "historical" else set())
    if set(raw) != expected or not isinstance(kind, str) or kind not in KINDS:
        raise PreprocessingPlanError(f"Candidate {name} has invalid kind or fields")
    sources = _names(raw["source_columns"], f"{name}.source_columns")
    if unknown := set(sources) - contracts.keys():
        raise PreprocessingPlanError(
            f"Candidate {name} has unknown sources {sorted(unknown)}"
        )
    if (
        not isinstance(raw["operation"], str)
        or raw["operation"] not in OPERATIONS[kind]
    ):
        raise PreprocessingPlanError(f"Candidate {name} has unsupported operation")
    if (
        not isinstance(raw["output_dimension"], int)
        or isinstance(raw["output_dimension"], bool)
        or raw["output_dimension"] != 1
    ):
        raise PreprocessingPlanError(f"Candidate {name} must have one scalar output")
    if not isinstance(raw["formula"], str) or not raw["formula"].strip():
        raise PreprocessingPlanError(f"Candidate {name} needs a formula")
    if not isinstance(raw["justification"], str) or not raw["justification"].strip():
        raise PreprocessingPlanError(f"Candidate {name} needs a justification")
    fit_parameters = raw["fit_parameters"]
    if (
        not isinstance(fit_parameters, list)
        or any(not isinstance(item, str) for item in fit_parameters)
        or len(fit_parameters) != len(set(fit_parameters))
        or set(fit_parameters) - FIT_PARAMETERS
    ):
        raise PreprocessingPlanError(f"Candidate {name} has invalid fit parameters")
    if set(fit_parameters) != OPERATION_FIT_PARAMETERS[raw["operation"]]:
        raise PreprocessingPlanError(
            f"Candidate {name} fit parameters do not match its operation"
        )
    if (
        not isinstance(raw["missing_policy"], str)
        or not isinstance(raw["unknown_policy"], str)
        or raw["missing_policy"] not in MISSING_POLICIES
        or raw["unknown_policy"] not in UNKNOWN_POLICIES
    ):
        raise PreprocessingPlanError(
            f"Candidate {name} has invalid missing/unknown policy"
        )
    for source in sources:
        contract = contracts[source]
        if (
            contract.decision_status == "excluded"
            or contract.prediction_time_availability == "unavailable"
        ):
            raise PreprocessingPlanError(
                f"Candidate {name} uses prohibited source {source}"
            )
        if (
            "identifier" in contract.semantic_roles
            or "target" in contract.semantic_roles
        ):
            raise PreprocessingPlanError(
                f"Candidate {name} uses identifier/target {source}"
            )
        if "temporal" in contract.semantic_roles and kind != "historical":
            raise PreprocessingPlanError(
                f"Candidate {name} uses raw time as a direct input"
            )
        if (
            source != "TransactionDT"
            and contract.experimental_eligibility != "conditional"
        ):
            raise PreprocessingPlanError(
                f"Candidate {name} uses source without conditional offline "
                f"eligibility: {source}"
            )
        if (
            source == "TransactionDT"
            and contract.experimental_eligibility != "context_only"
        ):
            raise PreprocessingPlanError(
                f"Candidate {name} needs context-only TransactionDT"
            )
    if kind == "historical":
        if raw["history_rule"] != STRICT_PRIOR_CUTOFF or "TransactionDT" not in sources:
            raise PreprocessingPlanError(
                f"Candidate {name} needs strictly prior raw offsets"
            )
    elif kind == "categorical":
        if (
            raw["missing_policy"] == "not_applicable"
            or raw["unknown_policy"] == "not_applicable"
        ):
            raise PreprocessingPlanError(
                f"Candidate {name} needs explicit missing and unknown policies"
            )
        if any(
            "nominal_categorical" not in contracts[source].semantic_roles
            for source in sources
        ):
            raise PreprocessingPlanError(f"Candidate {name} needs nominal sources")
    elif any(
        not (
            {"continuous_numeric", "discrete_numeric", "anonymized_numeric"}
            & set(contracts[source].semantic_roles)
        )
        for source in sources
    ):
        raise PreprocessingPlanError(f"Candidate {name} needs numeric sources")
    if kind == "numerical" and raw["unknown_policy"] != "not_applicable":
        raise PreprocessingPlanError(
            f"Candidate {name} numerical unknown policy must be not_applicable"
        )
    return FeatureCandidate(
        name=name,
        kind=kind,
        source_columns=sources,
        operation=raw["operation"],
        formula=raw["formula"],
        output_dimension=raw["output_dimension"],
        fit_parameters=tuple(fit_parameters),
        missing_policy=raw["missing_policy"],
        unknown_policy=raw["unknown_policy"],
        justification=raw["justification"],
        history_rule=raw.get("history_rule"),
    )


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
    models = raw["models"]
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


def _validate_categorical_config(
    raw: object,
    candidates: dict[str, FeatureCandidate],
    models: dict[str, dict[str, Any]],
    contracts: dict[str, FeatureContract],
) -> dict[str, Any]:
    """Validate train-fitted categorical policies without granting production use."""
    if not isinstance(raw, dict) or set(raw) != {
        "version",
        "fit_scope",
        "normalization",
        "rare_min_count",
        "reserved_indices",
        "frequency",
        "sources",
        "entity_index_sources",
        "models",
    }:
        raise PreprocessingPlanError("Categorical configuration schema is invalid")
    if (
        raw["version"] != 1
        or raw["fit_scope"] != "train_only"
        or raw["normalization"]
        != {
            "string": "exact",
            "integer": "integral_numeric",
            "empty_string": "missing",
            "whitespace": "preserve_exact",
            "nonfinite": "missing",
        }
        or not isinstance(raw["rare_min_count"], int)
        or isinstance(raw["rare_min_count"], bool)
        or raw["rare_min_count"] < 2
        or raw["reserved_indices"] != {"missing": 0, "unknown": 1, "rare": 2}
        or not isinstance(raw["frequency"], dict)
        or set(raw["frequency"]) != {"normalized", "unseen", "scope"}
        or not isinstance(raw["frequency"]["normalized"], bool)
        or raw["frequency"]["unseen"] != "zero"
        or raw["frequency"]["scope"] != "global_training_count"
    ):
        raise PreprocessingPlanError("Categorical fit or fallback policy is invalid")
    sources = raw["sources"]
    if (
        not isinstance(sources, dict)
        or not sources
        or any(
            not isinstance(name, str)
            or not isinstance(kind, str)
            or kind not in {"integer", "string"}
            or name not in contracts
            or "nominal_categorical" not in contracts[name].semantic_roles
            or contracts[name].experimental_eligibility != "conditional"
            for name, kind in sources.items()
        )
    ):
        raise PreprocessingPlanError(
            "Categorical sources need eligible nominal contracts"
        )
    entity_sources = raw["entity_index_sources"]
    if (
        not isinstance(entity_sources, list)
        or any(not isinstance(name, str) for name in entity_sources)
        or len(entity_sources) != len(set(entity_sources))
        or any(
            name not in sources or "graph_entity" not in contracts[name].semantic_roles
            for name in entity_sources
        )
    ):
        raise PreprocessingPlanError("Entity index sources need typed namespaces")
    configs = raw["models"]
    if not isinstance(configs, dict) or set(configs) != MODEL_FAMILIES:
        raise PreprocessingPlanError("Categorical config needs all model families")
    xgb = configs["xgboost"]
    if (
        not isinstance(xgb, dict)
        or set(xgb) != {"strategy", "candidates", "feature_type"}
        or xgb["strategy"] != "native_category_codes"
        or xgb["feature_type"] != "c"
    ):
        raise PreprocessingPlanError("XGBoost categorical declaration is invalid")
    names = _names(xgb["candidates"], "xgboost.categorical.candidates")
    if names != tuple(models["xgboost"]["categorical"]) or any(
        candidates[name].source_columns[0] not in sources for name in names
    ):
        raise PreprocessingPlanError("XGBoost categorical order changes proposal")
    if any(
        candidates[name].missing_policy != "separate_missing_index"
        or candidates[name].unknown_policy != "separate_unknown_index"
        for name in names
    ):
        raise PreprocessingPlanError("XGBoost missing and unknown indices must differ")
    for model in ("hgnn", "agaep_hgnn"):
        config = configs[model]
        if (
            not isinstance(config, dict)
            or config
            != {
                "strategy": "binary_indicator",
                "candidate": "product_c_indicator",
                "positive_category": "C",
                "nonpositive_policy": "zero_with_state_sidecar",
            }
            or candidates["product_c_indicator"].source_columns != ("ProductCD",)
            or candidates["product_c_indicator"].missing_policy
            != "binary_zero_with_state_sidecar"
            or candidates["product_c_indicator"].unknown_policy
            != "binary_zero_with_state_sidecar"
        ):
            raise PreprocessingPlanError(
                "Graph sixth dimension must remain ProductCD=C"
            )
    if configs["hgnn"] != configs["agaep_hgnn"]:
        raise PreprocessingPlanError("Graph categorical interfaces must match")
    return raw


def _validate_numerical_config(
    raw: object,
    candidates: dict[str, FeatureCandidate],
    models: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Keep executable numerical plans aligned with unapproved model proposals."""
    if not isinstance(raw, dict) or set(raw) != {
        "version",
        "transform_order",
        "nonfinite_policy",
        "all_missing_policy",
        "output_dtype",
        "models",
    }:
        raise PreprocessingPlanError("Numerical configuration schema is invalid")
    if (
        raw["version"] != 1
        or raw["transform_order"]
        != [
            "normalize_nonfinite",
            "capture_missing",
            "log1p",
            "median_impute",
            "scale",
        ]
        or not isinstance(raw["nonfinite_policy"], str)
        or raw["nonfinite_policy"] not in {"as_missing", "reject"}
        or not isinstance(raw["all_missing_policy"], str)
        or raw["all_missing_policy"] not in {"reject", "constant_zero"}
        or raw["output_dtype"] != "float64"
    ):
        raise PreprocessingPlanError(
            "Numerical order or missing-value policy is invalid"
        )
    model_configs = raw["models"]
    if not isinstance(model_configs, dict) or set(model_configs) != MODEL_FAMILIES:
        raise PreprocessingPlanError("Numerical config needs all three model families")
    for model, config in model_configs.items():
        if not isinstance(config, dict) or set(config) != {
            "candidates",
            "imputation",
            "scaler",
            "scale_sources",
            "log_sources",
            "indicator_sources",
        }:
            raise PreprocessingPlanError(f"{model}: numerical fields are invalid")
        names = _names(config["candidates"], f"{model}.numerical.candidates")
        expected = tuple(
            models["xgboost"]["numerical"]
            if model == "xgboost"
            else (
                name
                for name in models["hgnn"]["initial_six"]
                if candidates[name].kind == "numerical"
            )
        )
        allowed_orders = {expected}
        if model == "xgboost" and expected[0] == "amount_raw":
            allowed_orders.add(("amount_log1p", *expected[1:]))
        if names not in allowed_orders:
            raise PreprocessingPlanError(
                f"{model}: numerical candidates change the proposed model order"
            )
        sources = [candidates[name].source_columns[0] for name in names]
        if any(len(candidates[name].source_columns) != 1 for name in names):
            raise PreprocessingPlanError(f"{model}: numerical source must be scalar")
        if len(sources) != len(set(sources)):
            raise PreprocessingPlanError(f"{model}: numerical sources must be unique")
        scale = config["scaler"]
        impute = config["imputation"]
        if (
            not isinstance(scale, str)
            or scale not in {"none", "standard", "robust"}
            or not isinstance(impute, str)
            or impute not in {"native", "median"}
            or (model == "xgboost" and (impute != "native" or scale != "none"))
            or (model != "xgboost" and (impute != "median" or scale == "none"))
        ):
            raise PreprocessingPlanError(f"{model}: incompatible imputation or scaler")
        selected: dict[str, tuple[str, ...]] = {}
        for field in ("scale_sources", "log_sources", "indicator_sources"):
            value = config[field]
            if (
                not isinstance(value, list)
                or any(not isinstance(item, str) or not item for item in value)
                or len(value) != len(set(value))
            ):
                raise PreprocessingPlanError(
                    f"{model}.{field} needs unique source names"
                )
            selected[field] = tuple(value)
            if set(value) - set(sources):
                raise PreprocessingPlanError(f"{model}.{field} uses unknown sources")
        if (scale == "none") != (not selected["scale_sources"]):
            raise PreprocessingPlanError(f"{model}: scale sources do not match scaler")
        for name in names:
            candidate = candidates[name]
            source = candidate.source_columns[0]
            if (candidate.operation == "log1p") != (source in selected["log_sources"]):
                raise PreprocessingPlanError(f"{model}: log sources change proposal")
            if (candidate.operation == "robust_scale") != (
                source in selected["scale_sources"]
            ) and model != "xgboost":
                raise PreprocessingPlanError(f"{model}: scale sources change proposal")
        if model != "xgboost" and selected["indicator_sources"] != ("V13",):
            raise PreprocessingPlanError(
                f"{model}: only the proposed expanded V13 indicator is configured"
            )
    if model_configs["hgnn"] != model_configs["agaep_hgnn"]:
        raise PreprocessingPlanError("Graph numerical interfaces must be compatible")
    return raw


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
