"""CPU XGBoost training on validated, conditional offline feature matrices."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import polars as pl
import xgboost as xgb

from fraud_detection.features.assembly import AssembledFeatures, ModelFeatureConfig
from fraud_detection.features.contracts import read_unique_yaml
from fraud_detection.features.preprocessing import PreprocessingPlan


class XGBoostTrainingError(ValueError):
    """Raised when training configuration, features or provenance are invalid."""


@dataclass(frozen=True)
class XGBoostConfig:
    """Provisional CPU parameters and optional validation-only early stopping."""

    seed: int
    num_boost_round: int
    early_stopping_rounds: int | None
    params: dict[str, str | int | float]


@dataclass(frozen=True)
class TrainedXGBoost:
    """Trained booster and measured synthetic or future training metadata."""

    booster: xgb.Booster
    runtime_seconds: float
    scale_pos_weight: float | None
    evaluation_history: dict[str, dict[str, list[float]]]


_PARAM_KEYS = {
    "objective",
    "tree_method",
    "device",
    "eval_metric",
    "max_depth",
    "eta",
    "min_child_weight",
    "subsample",
    "colsample_bytree",
    "nthread",
}
_BLOCKED_INPUTS = {"TransactionID", "TransactionDT", "isFraud"}


def load_xgboost_config(path: Path) -> XGBoostConfig:
    """Load a strict, provisional binary logistic CPU training configuration."""
    raw = read_unique_yaml(path)
    if (
        not isinstance(raw, dict)
        or set(raw)
        != {
            "version",
            "status",
            "seed",
            "num_boost_round",
            "early_stopping_rounds",
            "params",
        }
        or raw["version"] != 1
        or raw["status"] != "provisional_offline"
    ):
        raise XGBoostTrainingError(
            "XGBoost config must be a version 1 offline proposal"
        )
    params = raw["params"]
    if not isinstance(params, dict) or set(params) != _PARAM_KEYS:
        raise XGBoostTrainingError("XGBoost parameter keys differ from CPU contract")
    if (params["objective"], params["tree_method"], params["device"]) != (
        "binary:logistic",
        "hist",
        "cpu",
    ) or params["eval_metric"] not in {"logloss", "aucpr"}:
        raise XGBoostTrainingError("XGBoost requires binary:logistic, hist and cpu")
    integer_keys = ("seed", "num_boost_round")
    if any(type(raw[key]) is not int or raw[key] < 0 for key in integer_keys):
        raise XGBoostTrainingError("Seed and boosting rounds must be integers")
    if raw["num_boost_round"] == 0 or (
        raw["early_stopping_rounds"] is not None
        and (
            type(raw["early_stopping_rounds"]) is not int
            or raw["early_stopping_rounds"] <= 0
        )
    ):
        raise XGBoostTrainingError(
            "Boosting and early stopping rounds must be positive"
        )
    if any(
        type(params[key]) is not int or params[key] <= 0
        for key in ("max_depth", "nthread")
    ):
        raise XGBoostTrainingError(
            "Depth and CPU thread count must be positive integers"
        )
    for key in ("eta", "min_child_weight", "subsample", "colsample_bytree"):
        value = params[key]
        if type(value) not in {int, float} or not math.isfinite(value) or value <= 0:
            raise XGBoostTrainingError(f"{key} must be a finite positive number")
    if params["eta"] > 1 or params["subsample"] > 1 or params["colsample_bytree"] > 1:
        raise XGBoostTrainingError("eta and sampling fractions cannot exceed one")
    return XGBoostConfig(
        raw["seed"], raw["num_boost_round"], raw["early_stopping_rounds"], params
    )


def _expected_types(
    spec: ModelFeatureConfig, plan: PreprocessingPlan
) -> tuple[str, ...]:
    allowed = {"xgboost_baseline", "xgboost_expanded"}
    historical = tuple(plan.models["xgboost"]["historical"])
    allowed.update(f"xgboost_without_{name}" for name in historical)
    if spec.model != "xgboost" or spec.name not in allowed:
        raise XGBoostTrainingError(
            "Only proposed XGBoost feature variants are permitted"
        )
    if _BLOCKED_INPUTS.intersection(spec.candidates):
        raise XGBoostTrainingError(
            "Target, time and alignment ID cannot be model inputs"
        )
    proposed = plan.models["xgboost"]
    expected = tuple(proposed["numerical"] + proposed["categorical"])
    if spec.name == "xgboost_expanded":
        expected += historical
    elif spec.name.startswith("xgboost_without_"):
        removed = spec.name.removeprefix("xgboost_without_")
        expected += tuple(name for name in historical if name != removed)
    if spec.candidates != expected or len(expected) not in {8, 9, 10}:
        raise XGBoostTrainingError("XGBoost candidate order differs from proposal")
    categorical = set(proposed["categorical"])
    return tuple("c" if name in categorical else "q" for name in spec.candidates)


def _validate_features(
    features: AssembledFeatures, spec: ModelFeatureConfig, plan: PreprocessingPlan
) -> np.ndarray:
    expected = _expected_types(spec, plan)
    matrix = features.values
    ids = features.transaction_ids
    if matrix.columns != list(spec.candidates) or features.feature_types != expected:
        raise XGBoostTrainingError(
            "Feature order or categorical metadata differs from contract"
        )
    if (
        not matrix.height
        or len(ids) != matrix.height
        or ids.null_count()
        or ids.n_unique() != len(ids)
    ):
        raise XGBoostTrainingError("TransactionID alignment is missing or duplicated")
    for name, kind in zip(spec.candidates, expected, strict=True):
        series = matrix[name]
        if kind == "c":
            if series.dtype != pl.Int32 or series.null_count() or series.min() < 0:
                raise XGBoostTrainingError(
                    f"{name}: category codes must be nonnegative Int32"
                )
        elif series.dtype != pl.Float64 or series.is_infinite().any():
            raise XGBoostTrainingError(
                f"{name}: numerical values must be Float64 without infinity"
            )
    return matrix.to_numpy().astype(np.float64, copy=False)


def _labels(values: np.ndarray | list[int], rows: int) -> np.ndarray:
    labels = np.asarray(values)
    if labels.ndim != 1 or len(labels) != rows or not np.isin(labels, [0, 1]).all():
        raise XGBoostTrainingError("Labels must be aligned binary training outcomes")
    return labels.astype(np.float32)


def make_dmatrix(
    features: AssembledFeatures,
    spec: ModelFeatureConfig,
    plan: PreprocessingPlan,
    labels: np.ndarray | list[int] | None = None,
) -> xgb.DMatrix:
    """Preserve native missing values and explicit categorical feature types."""
    values = _validate_features(features, spec, plan)
    y = None if labels is None else _labels(labels, len(values))
    return xgb.DMatrix(
        values,
        label=y,
        feature_names=list(spec.candidates),
        feature_types=list(features.feature_types),
        enable_categorical=True,
    )


def training_scale_pos_weight(labels: np.ndarray | list[int]) -> float:
    """Calculate class weight only from the supplied training labels."""
    y = _labels(labels, len(labels))
    positive = int(y.sum())
    negative = len(y) - positive
    if not positive or not negative:
        raise XGBoostTrainingError("Class weighting requires both training classes")
    return negative / positive


def train_xgboost(
    train: AssembledFeatures,
    labels: np.ndarray | list[int],
    spec: ModelFeatureConfig,
    plan: PreprocessingPlan,
    config: XGBoostConfig,
    *,
    class_weighted: bool = False,
    positive_weight_fraction: float | None = None,
    validation: tuple[AssembledFeatures, np.ndarray | list[int]] | None = None,
) -> TrainedXGBoost:
    """Train a provisional CPU booster, with optional future validation stopping."""
    if tuple(
        config.params.get(key) for key in ("objective", "tree_method", "device")
    ) != ("binary:logistic", "hist", "cpu"):
        raise XGBoostTrainingError("Training requires binary:logistic, hist and cpu")
    if config.early_stopping_rounds is not None and validation is None:
        raise XGBoostTrainingError(
            "Early stopping requires a separate validation matrix"
        )
    training = make_dmatrix(train, spec, plan, labels)
    params = {**config.params, "seed": config.seed}
    if positive_weight_fraction is not None and (
        class_weighted
        or not math.isfinite(positive_weight_fraction)
        or not 0 <= positive_weight_fraction <= 1
    ):
        raise XGBoostTrainingError(
            "Positive weight fraction must be in [0, 1] "
            "and separate from class_weighted"
        )
    weight = training_scale_pos_weight(labels) if class_weighted else None
    if positive_weight_fraction is not None:
        ratio = training_scale_pos_weight(labels)
        weight = (
            1 + positive_weight_fraction * (ratio - 1)
            if positive_weight_fraction > 0
            else None
        )
    if weight is not None:
        params["scale_pos_weight"] = weight
    evals = [(training, "train")]
    if validation is not None:
        valid, valid_labels = validation
        evals.append((make_dmatrix(valid, spec, plan, valid_labels), "validation"))
    evaluation_history: dict[str, dict[str, list[float]]] = {}
    started = time.perf_counter()
    booster = xgb.train(
        params,
        training,
        num_boost_round=config.num_boost_round,
        evals=evals,
        evals_result=evaluation_history,
        early_stopping_rounds=config.early_stopping_rounds,
        verbose_eval=False,
    )
    return TrainedXGBoost(
        booster, time.perf_counter() - started, weight, evaluation_history
    )


def predict_proba(
    model: xgb.Booster,
    features: AssembledFeatures,
    spec: ModelFeatureConfig,
    plan: PreprocessingPlan,
) -> np.ndarray:
    """Predict class-one probabilities using the best stopping iteration if set."""
    matrix = make_dmatrix(features, spec, plan)
    kwargs: dict[str, Any] = {}
    if model.attr("best_iteration") is not None:
        kwargs["iteration_range"] = (0, int(model.best_iteration) + 1)
    probabilities = model.predict(matrix, validate_features=True, **kwargs)
    if len(probabilities) != matrix.num_row() or not np.isfinite(probabilities).all():
        raise XGBoostTrainingError(
            "Predicted probabilities are non-finite or misaligned"
        )
    return probabilities


def load_feature_artifact(
    directory: Path,
    spec: ModelFeatureConfig,
    plan: PreprocessingPlan,
    *,
    expected_training_sha256: str,
    expected_contract_sha256: str,
    expected_configuration_sha256: str,
) -> tuple[AssembledFeatures, dict[str, Any]]:
    """Read a train-derived matrix only after hash, schema and provenance checks."""
    schema = json.loads((directory / f"{spec.name}_schema.json").read_text())
    expected = _expected_types(spec, plan)
    if (
        schema.get("schema_version") != 1
        or schema.get("status") != "experimental_offline"
        or schema.get("model") != "xgboost"
        or schema.get("configuration") != spec.name
        or schema.get("training_sha256") != expected_training_sha256
        or schema.get("contract_sha256") != expected_contract_sha256
        or schema.get("configuration_sha256") != expected_configuration_sha256
        or schema.get("feature_names") != list(spec.candidates)
        or schema.get("feature_types") != list(expected)
        or schema.get("matrix_file") != f"{spec.name}.parquet"
        or schema.get("states_file") != f"{spec.name}_states.parquet"
    ):
        raise XGBoostTrainingError(
            "Feature artifact schema or training provenance changed"
        )
    paths = {
        "matrix_sha256": directory / schema["matrix_file"],
        "states_sha256": directory / schema["states_file"],
        "alignment_sha256": directory / "transaction_ids.parquet",
    }
    if any(
        hashlib.sha256(path.read_bytes()).hexdigest() != schema.get(key)
        for key, path in paths.items()
    ):
        raise XGBoostTrainingError("Feature artifact checksum mismatch")
    values = pl.read_parquet(paths["matrix_sha256"])
    ids = pl.read_parquet(paths["alignment_sha256"])
    states = pl.read_parquet(paths["states_sha256"])
    if (
        ids.columns != ["TransactionID"]
        or schema.get("rows") != values.height
        or schema.get("dtypes") != [str(item) for item in values.dtypes]
        or states.height != values.height
    ):
        raise XGBoostTrainingError(
            "Feature artifact row count, alignment or dtypes changed"
        )
    features = AssembledFeatures(ids["TransactionID"], values, expected, states)
    _validate_features(features, spec, plan)
    return features, schema


def save_model(model: xgb.Booster, path: Path) -> None:
    """Serialize a portable JSON booster with feature names and types."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix != ".json":
        raise XGBoostTrainingError("XGBoost models must use JSON serialization")
    model.save_model(path)


def load_model(
    path: Path, spec: ModelFeatureConfig, plan: PreprocessingPlan
) -> xgb.Booster:
    """Load JSON and verify the stored feature schema before inference."""
    model = xgb.Booster()
    model.load_model(path)
    if model.feature_names != list(spec.candidates) or model.feature_types != list(
        _expected_types(spec, plan)
    ):
        raise XGBoostTrainingError("Serialized model feature schema changed")
    return model


def log_training_run(
    result: TrainedXGBoost,
    config: XGBoostConfig,
    schema: dict[str, Any],
    model_path: Path,
    tracking_db: Path,
    metrics: dict[str, float],
    *,
    git_commit: str,
    experiment: str = "xgboost_synthetic_phase5a",
) -> str:
    """Log local-only model evidence and artifacts to an explicit SQLite store."""
    tracking_db.parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{tracking_db.resolve()}")
    client = mlflow.tracking.MlflowClient()
    if client.get_experiment_by_name(experiment) is None:
        client.create_experiment(
            experiment,
            artifact_location=(tracking_db.parent / "artifacts").resolve().as_uri(),
        )
    mlflow.set_experiment(experiment)
    with mlflow.start_run() as run:
        mlflow.log_params(
            {
                **config.params,
                "seed": config.seed,
                "num_boost_round": config.num_boost_round,
                "class_weighted": result.scale_pos_weight is not None,
                "scale_pos_weight": result.scale_pos_weight or 1.0,
            }
        )
        mlflow.log_metrics(
            {**metrics, "training_runtime_seconds": result.runtime_seconds}
        )
        mlflow.set_tags(
            {
                "git_commit": git_commit,
                "python": platform.python_version(),
                "operating_system": platform.system(),
                "machine": platform.machine(),
                "xgboost": xgb.__version__,
                "mlflow": mlflow.__version__,
                "feature_status": schema["status"],
            }
        )
        mlflow.log_dict(schema, "feature_schema.json")
        mlflow.log_dict(
            {
                "seed": config.seed,
                "num_boost_round": config.num_boost_round,
                "early_stopping_rounds": config.early_stopping_rounds,
                "params": config.params,
            },
            "xgboost_config.json",
        )
        mlflow.log_artifact(str(model_path), artifact_path="model")
        return run.info.run_id
