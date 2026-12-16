"""Validate proposed scalar features and their source eligibility."""

from __future__ import annotations

from dataclasses import dataclass

from fraud_detection.features.contracts import STRICT_PRIOR_CUTOFF, FeatureContract
from fraud_detection.features.preprocessing_config import PreprocessingPlanError, _names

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


def _validate_candidate_fields(
    name: str, raw: object, contracts: dict[str, FeatureContract]
) -> tuple[str, tuple[str, ...], list[str]]:
    """Check scalar candidate schema, operation and fitting declarations."""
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
    return kind, sources, fit_parameters


def _validate_candidate_sources(
    name: str,
    sources: tuple[str, ...],
    kind: str,
    contracts: dict[str, FeatureContract],
) -> None:
    """Reject unavailable, excluded and leakage-prone source columns."""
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


def _validate_candidate_roles(
    name: str,
    raw: dict,
    sources: tuple[str, ...],
    kind: str,
    contracts: dict[str, FeatureContract],
) -> None:
    """Require source types and strict historical cutoffs by candidate kind."""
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


def _candidate(
    name: str, raw: object, contracts: dict[str, FeatureContract]
) -> FeatureCandidate:
    kind, sources, fit_parameters = _validate_candidate_fields(name, raw, contracts)
    _validate_candidate_sources(name, sources, kind, contracts)
    _validate_candidate_roles(name, raw, sources, kind, contracts)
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
