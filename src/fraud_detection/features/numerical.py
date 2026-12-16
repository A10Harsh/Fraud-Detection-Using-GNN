"""Training-fitted numerical preprocessing for conditional offline experiments."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from fraud_detection.errors import DataValidationError
from fraud_detection.features.preprocessing import (
    PreprocessingPlan,
    validate_artifact_manifest,
    validate_fit_request,
)


class NumericalPreprocessingError(DataValidationError):
    """Raised for unsafe numerical inputs, invalid domains or artifact schemas."""


@dataclass(frozen=True)
class FittedNumerical:
    """Frozen training statistics; transform never estimates replacements."""

    model: str
    source_columns: tuple[str, ...]
    candidate_names: tuple[str, ...]
    parameters: dict[str, dict[str, float | int | bool | None]]
    manifest: dict[str, Any]


def _config_hash(plan: PreprocessingPlan) -> str:
    encoded = json.dumps(plan.numerical, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _model_config(plan: PreprocessingPlan, model: str) -> dict[str, Any]:
    try:
        return plan.numerical["models"][model]
    except KeyError as exc:
        raise NumericalPreprocessingError(f"Unknown numerical model: {model}") from exc


def _sources(plan: PreprocessingPlan, model: str) -> tuple[str, ...]:
    return tuple(
        plan.candidates[name].source_columns[0]
        for name in _model_config(plan, model)["candidates"]
    )


def _check_frame(frame: pl.DataFrame, sources: tuple[str, ...]) -> None:
    if not isinstance(frame, pl.DataFrame) or set(frame.columns) != set(sources):
        raise NumericalPreprocessingError(
            f"Numerical input needs exactly {list(sources)}; "
            "remove target, IDs and extra fields"
        )
    if frame.height == 0:
        raise NumericalPreprocessingError("Numerical input cannot be empty")


def _column(
    frame: pl.DataFrame, source: str, *, nonfinite_policy: str
) -> tuple[np.ndarray, np.ndarray]:
    try:
        values = np.asarray(frame[source].to_numpy(), dtype=np.float64).copy()
    except (TypeError, ValueError) as exc:
        raise NumericalPreprocessingError(f"{source} must be numerical") from exc
    missing = ~np.isfinite(values)
    if nonfinite_policy == "reject" and np.any(missing):
        raise NumericalPreprocessingError(
            f"{source} contains nonfinite values or nulls"
        )
    values[missing] = np.nan
    return values, missing


def _log_values(values: np.ndarray, source: str) -> np.ndarray:
    valid = np.isfinite(values)
    if np.any(values[valid] < 0):
        raise NumericalPreprocessingError(
            f"{source} log1p requires nonnegative observed values"
        )
    return np.log1p(values)


def fit_numerical(
    frame: pl.DataFrame,
    plan: PreprocessingPlan,
    model: str,
    *,
    split: str,
    actual_sha256: str,
    manifest_train_sha256: str,
    contract_sha256: str,
) -> FittedNumerical:
    """Estimate imputation and scaling values only from the verified train split."""
    validate_fit_request(split, actual_sha256, manifest_train_sha256)
    config = _model_config(plan, model)
    sources = _sources(plan, model)
    _check_frame(frame, sources)
    params: dict[str, dict[str, float | int | bool | None]] = {}
    for candidate, source in zip(config["candidates"], sources, strict=True):
        values, missing = _column(
            frame, source, nonfinite_policy=plan.numerical["nonfinite_policy"]
        )
        if plan.candidates[candidate].missing_policy == "reject_unexpected" and np.any(
            missing
        ):
            raise NumericalPreprocessingError(f"{source} has unexpected missing values")
        if source in config["log_sources"]:
            values = _log_values(values, source)
        observed = values[~missing]
        all_missing = observed.size == 0
        if all_missing and plan.numerical["all_missing_policy"] == "reject":
            raise NumericalPreprocessingError(
                f"{source} is entirely missing; choose an explicit fallback"
            )
        median = float(np.median(observed)) if not all_missing else 0.0
        if config["imputation"] == "median" or all_missing:
            values[missing] = median
        center = 0.0
        scale = 1.0
        if source in config["scale_sources"]:
            if config["scaler"] == "standard":
                center = float(np.mean(values))
                scale = float(np.std(values))
            elif config["scaler"] == "robust":
                center = float(np.median(values))
                q25, q75 = np.percentile(values, [25, 75])
                scale = float(q75 - q25)
            if not np.isfinite(scale) or scale == 0:
                scale = 1.0
        params[source] = {
            "median": median
            if config["imputation"] == "median" or all_missing
            else None,
            "center": center,
            "scale": scale,
            "missing_count": int(missing.sum()),
            "all_missing": all_missing,
        }
    manifest = validate_artifact_manifest(
        {
            "schema_version": 1,
            "kind": "fitted_parameters",
            "training_sha256": actual_sha256,
            "config_sha256": _config_hash(plan),
            "contract_sha256": contract_sha256,
            "scope": "train_only",
            "last_raw_offset": None,
        }
    )
    return FittedNumerical(
        model,
        sources,
        tuple(config["candidates"]),
        params,
        manifest,
    )


def output_columns(
    fitted: FittedNumerical, plan: PreprocessingPlan, *, variant: str
) -> tuple[str, ...]:
    """Return deterministic numerical names without claiming a complete graph vector."""
    config = _model_config(plan, fitted.model)
    allowed = (
        {"numerical_base", "numerical_with_indicators"}
        if fitted.model == "xgboost"
        else {"initial_six", "expanded"}
    )
    if variant not in allowed:
        raise NumericalPreprocessingError(f"Invalid {fitted.model} variant: {variant}")
    names = [
        _output_name(candidate, source, config)
        for candidate, source in zip(
            fitted.candidate_names, fitted.source_columns, strict=True
        )
    ]
    if variant in {"numerical_with_indicators", "expanded"}:
        names.extend(f"{source}__missing" for source in config["indicator_sources"])
    return tuple(names)


def _output_name(candidate: str, source: str, config: dict[str, Any]) -> str:
    """Name standard-scaled alternatives without implying robust scaling."""
    if config["scaler"] == "standard" and source in config["scale_sources"]:
        return f"{candidate.removesuffix('_robust')}_standard"
    return candidate


def transform_numerical(
    frame: pl.DataFrame,
    fitted: FittedNumerical,
    plan: PreprocessingPlan,
    *,
    variant: str,
) -> pl.DataFrame:
    """Apply saved parameters in declared order; never estimate from this frame."""
    config = _model_config(plan, fitted.model)
    if (
        fitted.manifest["config_sha256"] != _config_hash(plan)
        or fitted.source_columns != _sources(plan, fitted.model)
        or fitted.candidate_names != tuple(config["candidates"])
        or set(fitted.parameters) != set(fitted.source_columns)
    ):
        raise NumericalPreprocessingError("Fitted parameters do not match this plan")
    _check_frame(frame, fitted.source_columns)
    names = output_columns(fitted, plan, variant=variant)
    outputs: dict[str, np.ndarray] = {}
    for candidate, source in zip(
        fitted.candidate_names, fitted.source_columns, strict=True
    ):
        values, missing = _column(
            frame, source, nonfinite_policy=plan.numerical["nonfinite_policy"]
        )
        if plan.candidates[candidate].missing_policy == "reject_unexpected" and np.any(
            missing
        ):
            raise NumericalPreprocessingError(f"{source} has unexpected missing values")
        if source in config["log_sources"]:
            values = _log_values(values, source)
        params = fitted.parameters[source]
        median = params["median"]
        if median is not None:
            values[missing] = float(median)
        if source in config["scale_sources"]:
            values = (values - float(params["center"])) / float(params["scale"])
        if config["imputation"] == "median" and not np.all(np.isfinite(values)):
            raise NumericalPreprocessingError(f"{source} neural output is not finite")
        outputs[_output_name(candidate, source, config)] = values
    if variant in {"numerical_with_indicators", "expanded"}:
        for source in config["indicator_sources"]:
            _, missing = _column(
                frame, source, nonfinite_policy=plan.numerical["nonfinite_policy"]
            )
            outputs[f"{source}__missing"] = missing.astype(np.float64)
    result = pl.DataFrame(outputs)
    if tuple(result.columns) != names or any(
        dtype != pl.Float64 for dtype in result.dtypes
    ):
        raise NumericalPreprocessingError("Numerical output schema is invalid")
    return result


def save_fitted_numerical(path: Path, fitted: FittedNumerical) -> None:
    """Write a fitted-parameter artifact outside the Git-tracked source tree."""
    validate_artifact_manifest(fitted.manifest)
    payload = {
        "schema_version": 1,
        "model": fitted.model,
        "source_columns": list(fitted.source_columns),
        "candidate_names": list(fitted.candidate_names),
        "parameters": fitted.parameters,
        "manifest": fitted.manifest,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )


def load_fitted_numerical(
    path: Path,
    plan: PreprocessingPlan,
    *,
    expected_train_sha256: str,
    expected_contract_sha256: str,
) -> FittedNumerical:
    """Load and schema-check saved statistics; never refit during readback."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if (
            not isinstance(raw, dict)
            or set(raw)
            != {
                "schema_version",
                "model",
                "source_columns",
                "candidate_names",
                "parameters",
                "manifest",
            }
            or raw["schema_version"] != 1
        ):
            raise ValueError("schema fields/version mismatch")
        model = raw["model"]
        config = _model_config(plan, model)
        sources = _sources(plan, model)
        if (
            raw["source_columns"] != list(sources)
            or raw["candidate_names"] != config["candidates"]
            or not isinstance(raw["parameters"], dict)
            or set(raw["parameters"]) != set(sources)
        ):
            raise ValueError("source order or parameter keys mismatch")
        manifest = validate_artifact_manifest(raw["manifest"])
        if (
            manifest["kind"] != "fitted_parameters"
            or manifest["config_sha256"] != _config_hash(plan)
            or manifest["training_sha256"] != expected_train_sha256
            or manifest["contract_sha256"] != expected_contract_sha256
        ):
            raise ValueError("manifest provenance mismatch")
        for source in sources:
            values = raw["parameters"][source]
            if not isinstance(values, dict) or set(values) != {
                "median",
                "center",
                "scale",
                "missing_count",
                "all_missing",
            }:
                raise ValueError(f"{source} parameter schema mismatch")
            if (
                (
                    values["median"] is not None
                    and (
                        not isinstance(values["median"], (int, float))
                        or not np.isfinite(values["median"])
                    )
                )
                or any(
                    not isinstance(values[key], (int, float))
                    or not np.isfinite(values[key])
                    for key in ("center", "scale")
                )
                or values["scale"] <= 0
                or not isinstance(values["missing_count"], int)
                or values["missing_count"] < 0
                or not isinstance(values["all_missing"], bool)
            ):
                raise ValueError(f"{source} parameter values invalid")
        return FittedNumerical(
            model, sources, tuple(raw["candidate_names"]), raw["parameters"], manifest
        )
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise NumericalPreprocessingError(
            f"Cannot load fitted numerical artifact {path}: {exc}"
        ) from exc
