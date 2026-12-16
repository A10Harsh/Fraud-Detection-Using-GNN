"""Train-only experimental matrix artifacts and feature assessment."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import resource
import sys
import time
from pathlib import Path
from typing import Any

import polars as pl

from fraud_detection.features.assembly import (
    AssembledFeatures,
    FeatureAssemblyError,
    ModelFeatureConfig,
    assemble_model_features,
    config_digest,
    load_model_feature_config,
)
from fraud_detection.features.categorical import load_fitted_categorical
from fraud_detection.features.contracts import load_contract
from fraud_detection.features.historical import _digest, load_historical_config
from fraud_detection.features.inventory import training_source
from fraud_detection.features.numerical import load_fitted_numerical
from fraud_detection.features.preprocessing import load_preprocessing_plan
from fraud_detection.splitting.pipeline import sha256


def save_assembled(
    directory: Path,
    features: AssembledFeatures,
    spec: ModelFeatureConfig,
    provenance: dict[str, str],
) -> dict[str, Any]:
    """Write separate matrix, alignment and state artifacts with exact schema."""
    if (
        features.values.columns != list(spec.candidates)
        or len(features.feature_types) != len(spec.candidates)
        or features.values.height != len(features.transaction_ids)
        or features.states.height != len(features.transaction_ids)
        or features.transaction_ids.null_count()
        or features.transaction_ids.n_unique() != len(features.transaction_ids)
    ):
        raise FeatureAssemblyError(
            "Cannot serialize changed feature order, row counts or alignment IDs"
        )
    directory.mkdir(parents=True, exist_ok=True)
    matrix_path = directory / f"{spec.name}.parquet"
    states_path = directory / f"{spec.name}_states.parquet"
    features.values.write_parquet(matrix_path)
    features.states.write_parquet(states_path)
    if not pl.read_parquet(matrix_path).equals(features.values) or not pl.read_parquet(
        states_path
    ).equals(features.states):
        raise FeatureAssemblyError(
            "Model feature artifact readback differs from output"
        )
    schema: dict[str, Any] = {
        "schema_version": 1,
        "status": "experimental_offline",
        "model": spec.model,
        "configuration": spec.name,
        "rows": features.values.height,
        "feature_names": list(spec.candidates),
        "dtypes": [str(dtype) for dtype in features.values.dtypes],
        "feature_types": list(features.feature_types),
        "state_columns": features.states.columns,
        "matrix_sha256": sha256(matrix_path),
        "states_sha256": sha256(states_path),
        "matrix_bytes": matrix_path.stat().st_size,
        "estimated_matrix_memory_bytes": features.values.estimated_size(),
        **provenance,
    }
    (directory / f"{spec.name}_schema.json").write_text(
        json.dumps(schema, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return schema


def assess_features(features: AssembledFeatures) -> dict[str, Any]:
    """Report descriptive missingness, concentration and numeric correlation."""
    matrix = features.values
    columns: dict[str, Any] = {}
    for name, kind in zip(matrix.columns, features.feature_types, strict=True):
        series = matrix[name]
        missing = series.null_count() + (
            series.is_nan().sum() if series.dtype.is_float() else 0
        )
        infinite = int(series.is_infinite().sum()) if series.dtype.is_float() else 0
        observed = series.fill_nan(None) if series.dtype.is_float() else series
        counts = series.value_counts(sort=True)
        dominant = int(counts["count"][0]) if counts.height else 0
        columns[name] = {
            "missing_rows": int(missing),
            "infinite_rows": infinite,
            "unique_values": series.n_unique(),
            "dominant_share": round(dominant / matrix.height, 6)
            if matrix.height
            else None,
            "constant": series.n_unique() <= 1,
            "near_constant_99pct": dominant / matrix.height >= 0.99
            if matrix.height
            else False,
            "feature_type": kind,
            "min": observed.min() if kind == "q" else None,
            "median": observed.median() if kind == "q" else None,
            "max": observed.max() if kind == "q" else None,
        }
    numeric = [
        name
        for name, kind in zip(matrix.columns, features.feature_types, strict=True)
        if kind == "q"
    ]
    clean = matrix.select(
        pl.col(name).fill_nan(None) if matrix[name].dtype.is_float() else pl.col(name)
        for name in numeric
    )
    correlations = []
    for first, second in itertools.combinations(numeric, 2):
        value = clean.select(pl.corr(first, second)).item()
        if value is not None and math.isfinite(value):
            correlations.append(
                {"first": first, "second": second, "pearson": round(value, 6)}
            )
    correlations.sort(key=lambda item: abs(item["pearson"]), reverse=True)
    return {
        "columns": columns,
        "strongest_numeric_correlations": correlations[:5],
        "high_correlation_abs_ge_0_9": [
            item for item in correlations if abs(item["pearson"]) >= 0.9
        ],
    }


def run_training_assembly(root: Path) -> dict[str, Any]:
    """Load verified train artifacts, assemble six variants and record provenance."""
    started = time.perf_counter()
    contract_path = root / "configs/features/feature_contract.yaml"
    definitions = load_contract(contract_path)
    plan = load_preprocessing_plan(
        root / "configs/features/preprocessing.yaml", definitions
    )
    configs = load_model_feature_config(
        root / "configs/features/model_features.yaml", plan
    )
    source, manifest, train_hash = training_source(root)
    contract_hash = hashlib.sha256(contract_path.read_bytes()).hexdigest()
    output_dir = root / "artifacts/feature_engineering/model_features"
    categorical_path = (
        root / "artifacts/feature_engineering/categorical/fitted_categories.json"
    )
    fitted_cat = load_fitted_categorical(
        categorical_path,
        plan,
        expected_train_sha256=train_hash,
        expected_contract_sha256=contract_hash,
    )
    historical_path = (
        root / "artifacts/feature_engineering/historical/historical_features.parquet"
    )
    historical_report = json.loads(
        (historical_path.parent / "historical_metrics.json").read_text(encoding="utf-8")
    )
    historical_config = load_historical_config(
        root / "configs/features/historical.yaml", plan, definitions
    )
    if (
        historical_report["training_sha256"] != train_hash
        or historical_report["artifact_sha256"] != sha256(historical_path)
        or historical_report["config_sha256"] != _digest(historical_config)
        or historical_report["rows"] != manifest["splits"]["train"]["transaction_count"]
    ):
        raise FeatureAssemblyError(
            "Historical artifact provenance or row count mismatch"
        )
    historical = pl.read_parquet(historical_path)
    numerical_sources = {
        plan.candidates[name].source_columns[0]
        for name in plan.models["xgboost"]["numerical"]
        + plan.models["hgnn"]["initial_six"]
        if plan.candidates[name].kind == "numerical"
    }
    selected = [
        "TransactionID",
        *sorted(numerical_sources | set(fitted_cat.source_columns)),
    ]
    frame = source.select(selected).collect()
    if frame.height != historical.height:
        raise FeatureAssemblyError("Training and historical row counts differ")
    ids = frame["TransactionID"]
    output_dir.mkdir(parents=True, exist_ok=True)
    ids_path = output_dir / "transaction_ids.parquet"
    pl.DataFrame({"TransactionID": ids}).write_parquet(ids_path)
    if not pl.read_parquet(ids_path)["TransactionID"].equals(ids):
        raise FeatureAssemblyError("TransactionID alignment artifact readback failed")
    ids_hash = sha256(ids_path)
    provenance = {
        "training_sha256": train_hash,
        "contract_sha256": contract_hash,
        "configuration_sha256": config_digest(configs),
        "model_config_file_sha256": sha256(
            root / "configs/features/model_features.yaml"
        ),
        "preprocessing_config_file_sha256": sha256(
            root / "configs/features/preprocessing.yaml"
        ),
        "historical_config_sha256": historical_report["config_sha256"],
        "categorical_artifact_sha256": sha256(categorical_path),
        "historical_artifact_sha256": sha256(historical_path),
        "alignment_sha256": ids_hash,
    }
    schemas: dict[str, Any] = {}
    assessments: dict[str, Any] = {}
    for model in ("xgboost", "hgnn", "agaep_hgnn"):
        fitted_path = (
            root / f"artifacts/feature_engineering/numerical/{model}_fitted.json"
        )
        fitted_num = load_fitted_numerical(
            fitted_path,
            plan,
            expected_train_sha256=train_hash,
            expected_contract_sha256=contract_hash,
        )
        expanded_spec = configs[f"{model}_expanded"]
        prepared = assemble_model_features(
            frame, historical, plan, fitted_num, fitted_cat, expanded_spec
        )
        for spec in (
            configs[f"{model}_baseline" if model == "xgboost" else f"{model}_initial"],
            expanded_spec,
        ):
            selected_values = prepared.values.select(spec.candidates)
            selected_types = tuple(
                prepared.feature_types[expanded_spec.candidates.index(name)]
                for name in spec.candidates
            )
            states = (
                prepared.states.select("ProductCD__state")
                if model != "xgboost" and spec.name.endswith("initial")
                else prepared.states
            )
            current = AssembledFeatures(ids, selected_values, selected_types, states)
            schemas[spec.name] = save_assembled(
                output_dir,
                current,
                spec,
                {**provenance, "numerical_artifact_sha256": sha256(fitted_path)},
            )
            assessments[spec.name] = assess_features(current)
    for variant in ("initial", "expanded"):
        hgnn = pl.read_parquet(output_dir / f"hgnn_{variant}.parquet")
        agaep = pl.read_parquet(output_dir / f"agaep_hgnn_{variant}.parquet")
        if not hgnn.equals(agaep):
            raise FeatureAssemblyError("HGNN and AGAEP-HGNN feature interfaces differ")
    if sha256(root / "data/splits/train.parquet") != train_hash:
        raise FeatureAssemblyError("Training Parquet changed during assembly")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report = {
        "schema_version": 1,
        "status": "experimental_offline",
        "training_sha256": train_hash,
        "rows": frame.height,
        "runtime_seconds": round(time.perf_counter() - started, 3),
        "peak_rss_mb": round(
            peak / (1024 * 1024 if sys.platform == "darwin" else 1024), 1
        ),
        "schemas": schemas,
        "assessments": assessments,
    }
    (output_dir / "assessment.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report
