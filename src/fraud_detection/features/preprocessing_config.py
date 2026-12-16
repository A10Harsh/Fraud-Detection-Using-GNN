"""Validate model-specific numerical and categorical preprocessing proposals."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fraud_detection.errors import DataValidationError
from fraud_detection.features.contracts import MODEL_FAMILIES, FeatureContract

if TYPE_CHECKING:
    from fraud_detection.features.preprocessing_candidates import FeatureCandidate


class PreprocessingPlanError(DataValidationError):
    """Raised when a proposed plan could leak data or bypass feature approval."""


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


def _selected_numerical_sources(
    model: str,
    config: dict[str, Any],
    sources: list[str],
) -> dict[str, tuple[str, ...]]:
    """Validate configured source subsets and retain their order."""
    selected: dict[str, tuple[str, ...]] = {}
    for field in ("scale_sources", "log_sources", "indicator_sources"):
        value = config[field]
        if (
            not isinstance(value, list)
            or any(not isinstance(item, str) or not item for item in value)
            or len(value) != len(set(value))
        ):
            raise PreprocessingPlanError(f"{model}.{field} needs unique source names")
        selected[field] = tuple(value)
        if set(value) - set(sources):
            raise PreprocessingPlanError(f"{model}.{field} uses unknown sources")
    return selected


def _validate_numerical_model(
    model: str,
    config: object,
    candidates: dict[str, FeatureCandidate],
    models: dict[str, dict[str, Any]],
) -> None:
    """Validate one model's numerical vector and source transformations."""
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
    selected = _selected_numerical_sources(model, config, sources)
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
        _validate_numerical_model(model, config, candidates, models)
    if model_configs["hgnn"] != model_configs["agaep_hgnn"]:
        raise PreprocessingPlanError("Graph numerical interfaces must be compatible")
    return raw
