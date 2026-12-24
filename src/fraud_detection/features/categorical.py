"""Train-fitted categorical mappings for conditional offline experiments."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

from fraud_detection.errors import DataValidationError
from fraud_detection.features.preprocessing import (
    PreprocessingPlan,
    validate_artifact_manifest,
    validate_fit_request,
)

MISSING = 0
UNKNOWN = 1
RARE = 2


class CategoricalPreprocessingError(DataValidationError):
    """Raised for invalid category types, unsafe fitting or artifact schemas."""


@dataclass(frozen=True)
class FittedCategorical:
    """Frozen counts and deterministic indices from one training population."""

    source_columns: tuple[str, ...]
    training_rows: int
    counts: dict[str, dict[str, int]]
    missing_counts: dict[str, int]
    frequent_indices: dict[str, dict[str, int]]
    manifest: dict[str, Any]


@dataclass(frozen=True)
class CategoricalOutput:
    """Encoded values plus a separate state sidecar for missing/rare/unseen."""

    values: pl.DataFrame
    states: pl.DataFrame
    feature_types: tuple[str, ...]


def _config_hash(plan: PreprocessingPlan) -> str:
    encoded = json.dumps(plan.categorical, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def normalize_category(value: object, kind: str) -> str | None:
    """Tag exact strings and integral numbers without conflating their types."""
    if value is None:
        return None
    if kind == "string":
        if not isinstance(value, str):
            raise CategoricalPreprocessingError("String category has mixed value types")
        return None if value == "" else f"s:{value}"
    if kind == "integer":
        if isinstance(value, bool):
            raise CategoricalPreprocessingError("Boolean is not an integer category")
        if isinstance(value, int):
            return f"i:{value}"
        if isinstance(value, float):
            if math.isnan(value) or math.isinf(value):
                return None
            if not value.is_integer() or abs(value) > 2**53:
                raise CategoricalPreprocessingError(
                    "Integer category has fractional or imprecise value"
                )
            return f"i:{int(value)}"
        raise CategoricalPreprocessingError("Integer category has mixed value types")
    raise CategoricalPreprocessingError(f"Unknown category kind: {kind}")


def _check_frame(frame: pl.DataFrame, sources: tuple[str, ...]) -> None:
    if not isinstance(frame, pl.DataFrame) or set(frame.columns) != set(sources):
        raise CategoricalPreprocessingError(
            f"Categorical input needs exactly {list(sources)}; remove target and IDs"
        )
    if frame.height == 0:
        raise CategoricalPreprocessingError("Categorical input cannot be empty")


def fit_categorical(
    frame: pl.DataFrame,
    plan: PreprocessingPlan,
    *,
    split: str,
    actual_sha256: str,
    manifest_train_sha256: str,
    contract_sha256: str,
) -> FittedCategorical:
    """Count categories without labels using only the verified training split."""
    validate_fit_request(split, actual_sha256, manifest_train_sha256)
    sources = tuple(plan.categorical["sources"])
    _check_frame(frame, sources)
    counts: dict[str, dict[str, int]] = {}
    missing_counts: dict[str, int] = {}
    indices: dict[str, dict[str, int]] = {}
    threshold = plan.categorical["rare_min_count"]
    for source, kind in plan.categorical["sources"].items():
        tokens = (normalize_category(value, kind) for value in frame[source].to_list())
        observed: Counter[str] = Counter()
        missing = 0
        for token in tokens:
            if token is None:
                missing += 1
            else:
                observed[token] += 1
        counts[source] = dict(sorted(observed.items()))
        missing_counts[source] = missing
        frequent = sorted(
            token for token, count in observed.items() if count >= threshold
        )
        indices[source] = {token: index + 3 for index, token in enumerate(frequent)}
    product = normalize_category(
        plan.categorical["models"]["hgnn"]["positive_category"], "string"
    )
    if product not in indices["ProductCD"]:
        raise CategoricalPreprocessingError(
            "ProductCD=C must meet train-fitted support for the proposed "
            "sixth dimension"
        )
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
    return FittedCategorical(
        sources, frame.height, counts, missing_counts, indices, manifest
    )


def _state(token: str | None, counts: dict[str, int], indices: dict[str, int]) -> int:
    if token is None:
        return MISSING
    if token in indices:
        return indices[token]
    return RARE if token in counts else UNKNOWN


def _output_spec(
    fitted: FittedCategorical,
    plan: PreprocessingPlan,
    strategy: str,
    model: str | None,
) -> tuple[list[str], list[str], tuple[str, ...]]:
    """Resolve allowed strategy/model pairs and their ordered output schema."""
    if strategy == "native":
        if model != "xgboost":
            raise CategoricalPreprocessingError(
                "Native category codes are XGBoost-only"
            )
        candidates = plan.categorical["models"]["xgboost"]["candidates"]
        selected = [plan.candidates[name].source_columns[0] for name in candidates]
        names = candidates
        types = ("c",) * len(selected)
    elif strategy == "frequency":
        if model is not None:
            raise CategoricalPreprocessingError("Frequency mapping is model-neutral")
        selected = list(fitted.source_columns)
        names = [f"{source}__frequency" for source in selected]
        types = ("q",) * len(selected)
    elif strategy == "index":
        if model is not None:
            raise CategoricalPreprocessingError("Entity indices are model-neutral")
        selected = plan.categorical["entity_index_sources"]
        names = [f"{source}__index" for source in selected]
        types = ("index_not_numeric",) * len(selected)
    elif strategy == "hgnn_sixth":
        if model not in {"hgnn", "agaep_hgnn"}:
            raise CategoricalPreprocessingError("Sixth indicator needs a graph model")
        selected = ["ProductCD"]
        names = [plan.categorical["models"][model]["candidate"]]
        types = ("q",)
    else:
        raise CategoricalPreprocessingError(f"Unknown categorical strategy: {strategy}")
    return selected, names, types


def _frequency_values(
    tokens: list[str | None],
    codes: list[int],
    fitted: FittedCategorical,
    source: str,
    plan: PreprocessingPlan,
) -> pl.Series:
    """Use frozen support, pooling rare categories but keeping unseen support zero."""
    counts = fitted.counts[source]
    indices = fitted.frequent_indices[source]
    rare_count = sum(count for token, count in counts.items() if token not in indices)
    frequencies = []
    for token, code in zip(tokens, codes, strict=True):
        if code == MISSING:
            count = fitted.missing_counts[source]
        elif code == UNKNOWN:
            count = 0
        elif code == RARE:
            count = rare_count
        else:
            count = counts[token]
        frequencies.append(count)
    if plan.categorical["frequency"]["normalized"]:
        output = [count / fitted.training_rows for count in frequencies]
    else:
        output = [float(count) for count in frequencies]
    return pl.Series(output, dtype=pl.Float64)


def transform_categorical(
    frame: pl.DataFrame,
    fitted: FittedCategorical,
    plan: PreprocessingPlan,
    *,
    strategy: str,
    model: str | None = None,
) -> CategoricalOutput:
    """Apply frozen native, frequency, index or HGNN indicator mappings."""
    if fitted.manifest["config_sha256"] != _config_hash(
        plan
    ) or fitted.source_columns != tuple(plan.categorical["sources"]):
        raise CategoricalPreprocessingError(
            "Fitted categorical mapping does not match plan"
        )
    _check_frame(frame, fitted.source_columns)
    selected, names, types = _output_spec(fitted, plan, strategy, model)
    values: dict[str, pl.Series] = {}
    states: dict[str, pl.Series] = {}
    for source, name in zip(selected, names, strict=True):
        kind = plan.categorical["sources"][source]
        counts = fitted.counts[source]
        indices = fitted.frequent_indices[source]
        tokens = [normalize_category(value, kind) for value in frame[source].to_list()]
        codes = [_state(token, counts, indices) for token in tokens]
        states[f"{source}__state"] = pl.Series(codes, dtype=pl.Int32)
        if strategy == "frequency":
            values[name] = _frequency_values(tokens, codes, fitted, source, plan)
        elif strategy == "hgnn_sixth":
            target = normalize_category(
                plan.categorical["models"][model]["positive_category"], "string"
            )
            values[name] = pl.Series(
                [
                    float(token == target and code >= 3)
                    for token, code in zip(tokens, codes, strict=True)
                ],
                dtype=pl.Float64,
            )
        else:
            values[name] = pl.Series(codes, dtype=pl.Int32)
    result = CategoricalOutput(pl.DataFrame(values), pl.DataFrame(states), types)
    if (
        tuple(result.values.columns) != tuple(names)
        or result.values.height != frame.height
        or result.states.height != frame.height
        or (
            strategy in {"frequency", "hgnn_sixth"}
            and any(dtype != pl.Float64 for dtype in result.values.dtypes)
        )
        or (
            strategy in {"native", "index"}
            and any(dtype != pl.Int32 for dtype in result.values.dtypes)
        )
    ):
        raise CategoricalPreprocessingError("Categorical output schema is invalid")
    return result


def _validate_fitted(fitted: FittedCategorical, plan: PreprocessingPlan) -> None:
    """Reject corrupted or inconsistent count/index artifacts."""
    validate_artifact_manifest(fitted.manifest)
    if (
        fitted.manifest["kind"] != "fitted_parameters"
        or fitted.manifest["config_sha256"] != _config_hash(plan)
        or fitted.source_columns != tuple(plan.categorical["sources"])
        or not isinstance(fitted.training_rows, int)
        or fitted.training_rows <= 0
    ):
        raise CategoricalPreprocessingError(
            "Categorical artifact provenance is invalid"
        )
    for source in fitted.source_columns:
        counts = fitted.counts[source]
        missing = fitted.missing_counts[source]
        indices = fitted.frequent_indices[source]
        prefix = "i:" if plan.categorical["sources"][source] == "integer" else "s:"
        if (
            not isinstance(counts, dict)
            or not isinstance(indices, dict)
            or not isinstance(missing, int)
            or missing < 0
            or any(
                not isinstance(token, str)
                or not token.startswith(prefix)
                or token == "s:"
                or not isinstance(count, int)
                or count <= 0
                for token, count in counts.items()
            )
            or sum(counts.values()) + missing != fitted.training_rows
        ):
            raise CategoricalPreprocessingError(f"{source} category counts are invalid")
        expected = {
            token: i + 3
            for i, token in enumerate(
                sorted(
                    token
                    for token, count in counts.items()
                    if count >= plan.categorical["rare_min_count"]
                )
            )
        }
        if indices != expected:
            raise CategoricalPreprocessingError(
                f"{source} reserved/category indices collide"
            )


def save_fitted_categorical(
    path: Path, fitted: FittedCategorical, plan: PreprocessingPlan
) -> None:
    """Serialize count and category mappings with validated provenance."""
    _validate_fitted(fitted, plan)
    payload = {
        "schema_version": 1,
        "source_columns": list(fitted.source_columns),
        "training_rows": fitted.training_rows,
        "counts": fitted.counts,
        "missing_counts": fitted.missing_counts,
        "frequent_indices": fitted.frequent_indices,
        "manifest": fitted.manifest,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )


def load_fitted_categorical(
    path: Path,
    plan: PreprocessingPlan,
    *,
    expected_train_sha256: str,
    expected_contract_sha256: str,
) -> FittedCategorical:
    """Read category mappings, checking train/config/contract provenance."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if (
            not isinstance(raw, dict)
            or set(raw)
            != {
                "schema_version",
                "source_columns",
                "training_rows",
                "counts",
                "missing_counts",
                "frequent_indices",
                "manifest",
            }
            or raw["schema_version"] != 1
        ):
            raise ValueError("categorical artifact schema/version mismatch")
        fitted = FittedCategorical(
            tuple(raw["source_columns"]),
            raw["training_rows"],
            raw["counts"],
            raw["missing_counts"],
            raw["frequent_indices"],
            raw["manifest"],
        )
        _validate_fitted(fitted, plan)
        if (
            fitted.manifest["training_sha256"] != expected_train_sha256
            or fitted.manifest["contract_sha256"] != expected_contract_sha256
        ):
            raise ValueError("training or contract hash mismatch")
        return fitted
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        CategoricalPreprocessingError,
    ) as exc:
        raise CategoricalPreprocessingError(
            f"Cannot load categorical artifact {path}: {exc}"
        ) from exc
