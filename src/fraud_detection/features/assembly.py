"""Assemble proposed model matrices from frozen transforms and prior history."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from fraud_detection.errors import DataValidationError
from fraud_detection.features.categorical import (
    FittedCategorical,
    normalize_category,
    transform_categorical,
)
from fraud_detection.features.contracts import read_unique_yaml
from fraud_detection.features.numerical import FittedNumerical, transform_numerical
from fraud_detection.features.preprocessing import PreprocessingPlan


class FeatureAssemblyError(DataValidationError):
    """Raised for invalid model proposals, alignment, provenance or output schema."""


@dataclass(frozen=True)
class ModelFeatureConfig:
    """One named conditional offline feature ordering."""

    name: str
    model: str
    candidates: tuple[str, ...]


@dataclass(frozen=True)
class AssembledFeatures:
    """Model matrix with alignment IDs and state sidecars kept outside inputs."""

    transaction_ids: pl.Series
    values: pl.DataFrame
    feature_types: tuple[str, ...]
    states: pl.DataFrame


def validate_model_feature_config(
    raw: object, plan: PreprocessingPlan
) -> dict[str, ModelFeatureConfig]:
    """Require exact proposed variants while preserving original plan vectors."""
    if (
        not isinstance(raw, dict)
        or set(raw) != {"version", "status", "missing_policies", "configurations"}
        or raw["version"] != 1
        or raw["status"] != "proposed"
        or raw["missing_policies"]
        != {
            "device_mobile_indicator": "zero_with_state_sidecar",
            "graph_historical_missing_entity": "zero_with_state_sidecar",
        }
    ):
        raise FeatureAssemblyError(
            "Model feature configuration must remain a version 1 proposal"
        )
    xgb = plan.models["xgboost"]
    hgnn = plan.models["hgnn"]
    xgb_base = tuple(xgb["numerical"] + xgb["categorical"])
    graph_base = tuple(hgnn["initial_six"])
    expected = {
        "xgboost_baseline": ("xgboost", xgb_base),
        "xgboost_expanded": ("xgboost", xgb_base + tuple(xgb["historical"])),
        "hgnn_initial": ("hgnn", graph_base),
        "hgnn_expanded": ("hgnn", graph_base + tuple(hgnn["expanded"])),
        "agaep_hgnn_initial": ("agaep_hgnn", graph_base),
        "agaep_hgnn_expanded": ("agaep_hgnn", graph_base + tuple(hgnn["expanded"])),
    }
    configs = raw["configurations"]
    if not isinstance(configs, dict) or set(configs) != set(expected):
        raise FeatureAssemblyError(
            "Six baseline and expanded model variants are required"
        )
    result = {}
    for name, (model, names) in expected.items():
        item = configs[name]
        if (
            not isinstance(item, dict)
            or set(item) != {"model", "candidates"}
            or item["model"] != model
            or not isinstance(item["candidates"], list)
            or tuple(item["candidates"]) != names
            or len(names) != len(set(names))
            or set(names) - plan.candidates.keys()
        ):
            raise FeatureAssemblyError(
                f"{name}: proposed candidate order or model changed"
            )
        result[name] = ModelFeatureConfig(name, model, names)
    if (
        plan.candidates["device_mobile_indicator"].missing_policy
        != "blocked_until_defined"
    ):
        raise FeatureAssemblyError(
            "DeviceType fallback must remain an explicit experiment"
        )
    return result


def load_model_feature_config(
    path: Path, plan: PreprocessingPlan
) -> dict[str, ModelFeatureConfig]:
    """Load model-specific proposals with duplicate YAML keys rejected."""
    return validate_model_feature_config(read_unique_yaml(path), plan)


def config_digest(configs: dict[str, ModelFeatureConfig]) -> str:
    """Hash exact model names and candidate order for artifact provenance."""
    payload = {
        name: {"model": item.model, "candidates": item.candidates}
        for name, item in configs.items()
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _check_ids(ids: pl.Series, label: str) -> None:
    if ids.null_count() or ids.n_unique() != len(ids):
        raise FeatureAssemblyError(f"{label} has missing or duplicate TransactionID")


def _aligned_historical(ids: pl.Series, historical: pl.DataFrame) -> pl.DataFrame:
    if "TransactionID" not in historical.columns or historical.height != len(ids):
        raise FeatureAssemblyError("Historical row count or TransactionID is invalid")
    _check_ids(historical["TransactionID"], "Historical artifact")
    left = pl.DataFrame({"TransactionID": ids}).with_row_index("_row")
    aligned = left.join(historical, on="TransactionID", how="left", validate="1:1")
    if aligned.height != len(ids) or aligned["txn_velocity_prior"].null_count():
        raise FeatureAssemblyError("Historical TransactionID alignment is incomplete")
    return aligned.sort("_row").drop("_row")


def _device_indicator(
    frame: pl.DataFrame, fitted: FittedCategorical, plan: PreprocessingPlan
) -> tuple[pl.Series, pl.Series]:
    """Project exact fitted DeviceType=mobile support with an explicit state."""
    source = "DeviceType"
    kind = plan.categorical["sources"][source]
    positive = normalize_category("mobile", kind)
    counts = fitted.counts[source]
    frequent = fitted.frequent_indices[source]
    if positive not in frequent:
        raise FeatureAssemblyError("DeviceType=mobile lacks fitted category support")
    tokens = [normalize_category(value, kind) for value in frame[source].to_list()]
    states = [
        0 if token is None else frequent.get(token, 2 if token in counts else 1)
        for token in tokens
    ]
    values = [
        float(token == positive and code >= 3)
        for token, code in zip(tokens, states, strict=True)
    ]
    return pl.Series("device_mobile_indicator", values, dtype=pl.Float64), pl.Series(
        "DeviceType__state", states, dtype=pl.Int32
    )


def _transformed_columns(
    frame: pl.DataFrame,
    historical: pl.DataFrame,
    plan: PreprocessingPlan,
    numerical: FittedNumerical,
    categorical: FittedCategorical,
    spec: ModelFeatureConfig,
) -> tuple[dict[str, pl.Series], dict[str, pl.Series]]:
    """Reuse frozen transforms and explicit historical/category projections."""
    ids = frame["TransactionID"]
    numeric = transform_numerical(
        frame.select(numerical.source_columns),
        numerical,
        plan,
        variant="numerical_base"
        if spec.model == "xgboost"
        else "expanded"
        if spec.name.endswith("expanded")
        else "initial_six",
    )
    cat = transform_categorical(
        frame.select(categorical.source_columns),
        categorical,
        plan,
        strategy="native" if spec.model == "xgboost" else "hgnn_sixth",
        model=spec.model,
    )
    values = {name: numeric[name] for name in numeric.columns}
    values.update({name: cat.values[name] for name in cat.values.columns})
    states = {name: cat.states[name] for name in cat.states.columns}
    if "device_mobile_indicator" in spec.candidates:
        indicator, state = _device_indicator(frame, categorical, plan)
        values[indicator.name] = indicator
        states[state.name] = state
    if "v13_missing_flag" in spec.candidates:
        values["v13_missing_flag"] = values.pop("V13__missing").rename(
            "v13_missing_flag"
        )
    if any(plan.candidates[name].kind == "historical" for name in spec.candidates):
        aligned = _aligned_historical(ids, historical)
        for name in spec.candidates:
            if plan.candidates[name].kind == "historical":
                if name not in aligned.columns:
                    raise FeatureAssemblyError(f"Historical artifact lacks {name}")
                series = aligned[name]
                if spec.model != "xgboost" and series.null_count():
                    states[f"{name}__missing"] = series.is_null().cast(pl.Int32)
                    series = series.fill_null(0)
                values[name] = series.cast(pl.Float64)
    return values, states


def assemble_model_features(
    frame: pl.DataFrame,
    historical: pl.DataFrame,
    plan: PreprocessingPlan,
    numerical: FittedNumerical,
    categorical: FittedCategorical,
    spec: ModelFeatureConfig,
) -> AssembledFeatures:
    """Apply frozen transforms and align point-in-time history by TransactionID."""
    required = {"TransactionID", *numerical.source_columns, *categorical.source_columns}
    if not isinstance(frame, pl.DataFrame) or set(frame.columns) != required:
        raise FeatureAssemblyError(
            "Assembly input needs only declared sources and TransactionID; "
            "exclude target/time"
        )
    ids = frame["TransactionID"]
    _check_ids(ids, "Assembly input")
    if numerical.model != spec.model or not spec.candidates:
        raise FeatureAssemblyError("Numerical fit and model configuration mismatch")
    if (
        categorical.manifest["training_sha256"] != numerical.manifest["training_sha256"]
        or categorical.manifest["contract_sha256"]
        != numerical.manifest["contract_sha256"]
    ):
        raise FeatureAssemblyError(
            "Fitted numerical and categorical provenance differs"
        )
    values, states = _transformed_columns(
        frame, historical, plan, numerical, categorical, spec
    )
    if set(values) != set(spec.candidates) or len(values) != len(spec.candidates):
        raise FeatureAssemblyError("Model candidate columns are missing or duplicated")
    matrix = pl.DataFrame([values[name] for name in spec.candidates])
    if matrix.height != len(ids) or matrix.columns != list(spec.candidates):
        raise FeatureAssemblyError("Feature matrix row count or order changed")
    types = tuple(
        "c"
        if spec.model == "xgboost" and name in plan.models["xgboost"]["categorical"]
        else "q"
        for name in spec.candidates
    )
    if spec.model == "xgboost":
        for name, dtype in zip(spec.candidates, matrix.dtypes, strict=True):
            if dtype not in {pl.Float64, pl.Int32}:
                raise FeatureAssemblyError(f"{name}: XGBoost dtype is invalid")
    elif not all(matrix.select(pl.all().is_finite().all()).row(0)):
        raise FeatureAssemblyError("Graph transaction matrix must be finite")
    return AssembledFeatures(ids, matrix, types, pl.DataFrame(states))
