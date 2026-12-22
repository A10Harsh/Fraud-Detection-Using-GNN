"""Verified training and chronological validation features for Phase 5C."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import mlflow
import polars as pl

from fraud_detection.eda.access import scan_validation
from fraud_detection.features.assembly import (
    AssembledFeatures,
    ModelFeatureConfig,
    assemble_model_features,
    config_digest,
    load_model_feature_config,
)
from fraud_detection.features.categorical import load_fitted_categorical
from fraud_detection.features.contracts import load_contract, read_unique_yaml
from fraud_detection.features.historical import (
    load_historical_config,
    transform_historical,
)
from fraud_detection.features.inventory import training_source
from fraud_detection.features.numerical import load_fitted_numerical
from fraud_detection.features.preprocessing import (
    PreprocessingPlan,
    load_preprocessing_plan,
)
from fraud_detection.models.evaluation import evaluate_binary
from fraud_detection.models.training import (
    BaselineData,
    load_baseline_data,
    load_baseline_protocol,
)
from fraud_detection.models.xgboost import (
    XGBoostTrainingError,
    load_feature_artifact,
    load_model,
    load_xgboost_config,
    predict_proba,
)
from fraud_detection.splitting.pipeline import sha256


def load_ablation_specs(
    path: Path, expanded: ModelFeatureConfig, plan: PreprocessingPlan
) -> dict[str, ModelFeatureConfig]:
    """Allow only one-at-a-time removal of the two proposed history features."""
    raw = read_unique_yaml(path)
    historical = tuple(plan.models["xgboost"]["historical"])
    if (
        not isinstance(raw, dict)
        or set(raw) != {"version", "status", "reference", "removed_features"}
        or raw["version"] != 1
        or raw["status"] != "offline_experiment"
        or raw["reference"] != "xgboost_expanded"
        or not isinstance(raw["removed_features"], list)
        or tuple(raw["removed_features"]) != historical
        or len(historical) != 2
        or expanded.candidates[-2:] != historical
    ):
        raise XGBoostTrainingError(
            "Phase 5C requires the two declared history ablations"
        )
    return {
        name: ModelFeatureConfig(
            f"xgboost_without_{name}",
            "xgboost",
            tuple(candidate for candidate in expanded.candidates if candidate != name),
        )
        for name in historical
    }


def subset_features(
    features: AssembledFeatures,
    source: ModelFeatureConfig,
    target: ModelFeatureConfig,
) -> AssembledFeatures:
    """Select a declared subset while preserving row IDs and categorical types."""
    if (
        features.values.columns != list(source.candidates)
        or len(features.feature_types) != len(source.candidates)
        or len(target.candidates) != len(source.candidates) - 1
        or target.model != source.model
        or any(name not in source.candidates for name in target.candidates)
        or target.candidates
        != tuple(
            name
            for name in source.candidates
            if name not in set(source.candidates) - set(target.candidates)
        )
    ):
        raise XGBoostTrainingError("Ablation must preserve expanded feature order")
    kinds = dict(zip(source.candidates, features.feature_types, strict=True))
    return AssembledFeatures(
        features.transaction_ids,
        features.values.select(target.candidates),
        tuple(kinds[name] for name in target.candidates),
        features.states,
    )


def _expanded_data(
    root: Path,
) -> tuple[
    BaselineData,
    AssembledFeatures,
    AssembledFeatures,
    dict[str, Any],
    PreprocessingPlan,
    dict[str, ModelFeatureConfig],
]:
    """Verify train artifact and replay strictly prior history into validation."""
    baseline = load_baseline_data(root)
    contract_path = root / "configs/features/feature_contract.yaml"
    definitions = load_contract(contract_path)
    contract_hash = hashlib.sha256(contract_path.read_bytes()).hexdigest()
    plan = load_preprocessing_plan(
        root / "configs/features/preprocessing.yaml", definitions
    )
    configs = load_model_feature_config(
        root / "configs/features/model_features.yaml", plan
    )
    spec = configs["xgboost_expanded"]
    train, schema = load_feature_artifact(
        root / "artifacts/feature_engineering/model_features",
        spec,
        plan,
        expected_training_sha256=baseline.training_sha256,
        expected_contract_sha256=contract_hash,
        expected_configuration_sha256=config_digest(configs),
    )
    if not train.transaction_ids.equals(baseline.train.transaction_ids):
        raise XGBoostTrainingError("Expanded train IDs differ from baseline")
    numerical = load_fitted_numerical(
        root / "artifacts/feature_engineering/numerical/xgboost_fitted.json",
        plan,
        expected_train_sha256=baseline.training_sha256,
        expected_contract_sha256=contract_hash,
    )
    categorical = load_fitted_categorical(
        root / "artifacts/feature_engineering/categorical/fitted_categories.json",
        plan,
        expected_train_sha256=baseline.training_sha256,
        expected_contract_sha256=contract_hash,
    )
    historical_config = load_historical_config(
        root / "configs/features/historical.yaml", plan, definitions
    )
    history_columns = [
        "TransactionID",
        "TransactionDT",
        "TransactionAmt",
        *historical_config.entity_columns,
        historical_config.associated_column,
    ]
    source, _, source_hash = training_source(root)
    if source_hash != baseline.training_sha256:
        raise XGBoostTrainingError("Training split changed during history replay")
    train_history, state = transform_historical(
        source.select(history_columns).collect(), historical_config
    )
    history_path = (
        root / "artifacts/feature_engineering/historical/historical_features.parquet"
    )
    selected_history = ["TransactionID", *plan.models["xgboost"]["historical"]]
    if not train_history.select(selected_history).equals(
        pl.read_parquet(history_path, columns=selected_history)
    ):
        raise XGBoostTrainingError(
            "Replayed training history differs from DVC artifact"
        )
    selected = [
        "TransactionID",
        *sorted(set(numerical.source_columns) | set(categorical.source_columns)),
    ]
    validation_columns = list(dict.fromkeys([*selected, *history_columns]))
    validation_frame = (
        scan_validation(root / "data/splits/validation.parquet")
        .select(validation_columns)
        .collect()
    )
    if not validation_frame["TransactionID"].equals(
        baseline.validation.transaction_ids
    ):
        raise XGBoostTrainingError("Validation IDs differ from baseline")
    validation_history, _ = transform_historical(
        validation_frame.select(history_columns), historical_config, state
    )
    validation = assemble_model_features(
        validation_frame.select(selected),
        validation_history,
        plan,
        numerical,
        categorical,
        spec,
    )
    if validation.values.columns[
        :8
    ] != baseline.validation.values.columns or not validation.values.select(
        baseline.validation.values.columns
    ).equals(baseline.validation.values):
        raise XGBoostTrainingError("Expanded validation base features changed")
    if sha256(root / "data/splits/validation.parquet") != baseline.validation_sha256:
        raise XGBoostTrainingError("Validation split changed during history replay")
    return baseline, train, validation, schema, plan, configs


def _verify_baseline(
    root: Path,
    baseline: BaselineData,
    plan: PreprocessingPlan,
    spec: ModelFeatureConfig,
) -> dict[str, Any]:
    """Recheck Phase 5B hashes, feature names and saved validation predictions."""
    summary = json.loads((root / "models/xgboost/phase5b/summary.json").read_text())
    if (
        summary["training_sha256"] != baseline.training_sha256
        or summary["validation_sha256"] != baseline.validation_sha256
        or summary["feature_names"] != list(spec.candidates)
        or summary["training_rows"] != len(baseline.train_labels)
        or summary["validation_rows"] != len(baseline.validation_labels)
        or summary["early_stopping_metric"] != "xgboost_native_aucpr"
        or summary["threshold"] != 0.5
    ):
        raise XGBoostTrainingError("Phase 5B baseline protocol or lineage changed")
    protocol = load_baseline_protocol(root / "configs/models/xgboost_baseline.yaml")
    initial = load_xgboost_config(root / "configs/models/xgboost.yaml")
    expected_params = {
        **initial.params,
        "eval_metric": "aucpr",
        "seed": initial.seed,
        "num_boost_round": protocol.num_boost_round,
        "early_stopping_rounds": protocol.early_stopping_rounds,
        "feature_matrix_sha256": baseline.schema["matrix_sha256"],
        "training_sha256": baseline.training_sha256,
        "validation_sha256": baseline.validation_sha256,
    }
    mlflow.set_tracking_uri(
        f"sqlite:///{(root / 'models/xgboost/phase5b/mlflow.db').resolve()}"
    )
    client = mlflow.tracking.MlflowClient()
    for name in ("unweighted", "class_weighted"):
        run = client.get_run(summary["experiments"][name]["mlflow_run_id"])
        if any(
            run.data.params.get(key) != str(value)
            for key, value in expected_params.items()
        ) or run.data.params.get("class_weighted") != str(name == "class_weighted"):
            raise XGBoostTrainingError(f"Phase 5B {name} MLflow protocol changed")
        model = load_model(
            root / summary["experiments"][name]["model_path"], spec, plan
        )
        probabilities = predict_proba(model, baseline.validation, spec, plan)
        measured = evaluate_binary(baseline.validation_labels, probabilities)
        if (
            abs(
                measured["average_precision"]
                - summary["experiments"][name]["validation"]["average_precision"]
            )
            > 1e-12
        ):
            raise XGBoostTrainingError(f"Phase 5B {name} validation AP changed")
    return summary
