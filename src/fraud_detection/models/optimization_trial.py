"""Phase 5D search contract and fold-level Optuna objective."""

from __future__ import annotations

import platform
import resource
import statistics
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import mlflow
import optuna

from fraud_detection.features.assembly import ModelFeatureConfig
from fraud_detection.features.contracts import read_unique_yaml
from fraud_detection.features.preprocessing import PreprocessingPlan
from fraud_detection.models.evaluation import evaluate_binary
from fraud_detection.models.temporal_cv import TemporalFold
from fraud_detection.models.xgboost import (
    TrainedXGBoost,
    XGBoostConfig,
    XGBoostTrainingError,
    predict_proba,
    train_xgboost,
)

SEARCH_BOUNDS = {
    "max_depth": (2, 6),
    "learning_rate": (0.01, 0.2),
    "min_child_weight": (1.0, 50.0),
    "subsample": (0.6, 1.0),
    "colsample_bytree": (0.6, 1.0),
    "gamma": (0.0, 5.0),
    "reg_alpha": (0.00001, 10.0),
    "reg_lambda": (0.01, 100.0),
    "positive_weight_fraction": (0.0, 1.0),
}


@dataclass(frozen=True)
class OptimizationConfig:
    """Frozen Phase 5D search and post-search round selection rules."""

    seed: int
    pilot_trials: int
    total_trials: int
    num_boost_round: int
    early_stopping_rounds: int
    search_space: dict[str, tuple[int | float, int | float]]


def load_optimization_config(path: Path) -> OptimizationConfig:
    """Reject changes to the approved metric, fold design and search ranges."""
    raw = read_unique_yaml(path)
    if (
        not isinstance(raw, dict)
        or set(raw)
        != {
            "version",
            "status",
            "seed",
            "fold_count",
            "pilot_trials",
            "total_trials",
            "num_boost_round",
            "early_stopping_rounds",
            "final_round_rule",
            "search_space",
        }
        or raw["version"] != 1
        or raw["status"] != "offline_optimization"
        or raw["seed"] != 42
        or raw["fold_count"] != 3
        or raw["final_round_rule"] != "median_fold_best_iteration_plus_one"
        or raw["search_space"]
        != {name: list(bounds) for name, bounds in SEARCH_BOUNDS.items()}
    ):
        raise XGBoostTrainingError("Phase 5D optimization contract changed")
    if (
        type(raw["pilot_trials"]) is not int
        or type(raw["total_trials"]) is not int
        or not 1 <= raw["pilot_trials"] <= raw["total_trials"] <= 50
        or raw["pilot_trials"] != 5
        or raw["num_boost_round"] != 500
        or raw["early_stopping_rounds"] != 40
    ):
        raise XGBoostTrainingError("Phase 5D trial and stopping budget is invalid")
    return OptimizationConfig(
        raw["seed"],
        raw["pilot_trials"],
        raw["total_trials"],
        raw["num_boost_round"],
        raw["early_stopping_rounds"],
        {name: tuple(bounds) for name, bounds in raw["search_space"].items()},
    )


def sample_hyperparameters(
    trial: optuna.Trial, config: OptimizationConfig
) -> dict[str, float | int]:
    """Sample the fixed CPU search space, including relative class weighting."""
    space = config.search_space
    return {
        "max_depth": trial.suggest_int("max_depth", *space["max_depth"]),
        "learning_rate": trial.suggest_float(
            "learning_rate", *space["learning_rate"], log=True
        ),
        "min_child_weight": trial.suggest_float(
            "min_child_weight", *space["min_child_weight"], log=True
        ),
        "subsample": trial.suggest_float("subsample", *space["subsample"]),
        "colsample_bytree": trial.suggest_float(
            "colsample_bytree", *space["colsample_bytree"]
        ),
        "gamma": trial.suggest_float("gamma", *space["gamma"]),
        "reg_alpha": trial.suggest_float("reg_alpha", *space["reg_alpha"], log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", *space["reg_lambda"], log=True),
        "positive_weight_fraction": trial.suggest_float(
            "positive_weight_fraction", *space["positive_weight_fraction"]
        ),
    }


def training_config(
    initial: XGBoostConfig,
    selected: dict[str, float | int],
    rounds: int,
    early_stopping_rounds: int | None,
) -> XGBoostConfig:
    """Map search names to the existing CPU XGBoost training interface."""
    return replace(
        initial,
        num_boost_round=rounds,
        early_stopping_rounds=early_stopping_rounds,
        params={
            **initial.params,
            "eval_metric": "aucpr",
            "max_depth": selected["max_depth"],
            "eta": selected["learning_rate"],
            "min_child_weight": selected["min_child_weight"],
            "subsample": selected["subsample"],
            "colsample_bytree": selected["colsample_bytree"],
            "gamma": selected["gamma"],
            "reg_alpha": selected["reg_alpha"],
            "reg_lambda": selected["reg_lambda"],
        },
    )


def selected_rounds(fold_results: list[dict[str, Any]]) -> int:
    """Predeclared median of three fold best rounds, using one-based counts."""
    if len(fold_results) != 3 or any(
        type(item.get("best_iteration")) is not int or item["best_iteration"] < 0
        for item in fold_results
    ):
        raise XGBoostTrainingError("Final round rule requires three best iterations")
    return int(statistics.median(item["best_iteration"] + 1 for item in fold_results))


def _peak_rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (1024 * 1024 if platform.system() == "Darwin" else 1024), 2)


def _fold_result(
    fold: TemporalFold,
    result: TrainedXGBoost,
    spec: ModelFeatureConfig,
    plan: PreprocessingPlan,
) -> dict[str, Any]:
    train = evaluate_binary(
        fold.train_labels,
        predict_proba(result.booster, fold.train, spec, plan),
    )
    evaluation = evaluate_binary(
        fold.evaluation_labels,
        predict_proba(result.booster, fold.evaluation, spec, plan),
    )
    return {
        "fold": fold.number,
        "train_ap": train["average_precision"],
        "evaluation_ap": evaluation["average_precision"],
        "ap_gap": train["average_precision"] - evaluation["average_precision"],
        "evaluation_roc_auc": evaluation["roc_auc"],
        "evaluation_recall_at_1pct_fpr": evaluation["recall_at_1pct_fpr"],
        "best_iteration": result.booster.best_iteration,
        "scale_pos_weight": result.scale_pos_weight or 1.0,
        "runtime_seconds": result.runtime_seconds,
        "peak_rss_mb": _peak_rss_mb(),
    }


def _objective(
    trial: optuna.Trial,
    folds: list[TemporalFold],
    initial: XGBoostConfig,
    config: OptimizationConfig,
    spec: ModelFeatureConfig,
    plan: PreprocessingPlan,
) -> float:
    selected = sample_hyperparameters(trial, config)
    model_config = training_config(
        initial, selected, config.num_boost_round, config.early_stopping_rounds
    )
    fold_results: list[dict[str, Any]] = []
    started = time.perf_counter()
    with mlflow.start_run(run_name=f"trial_{trial.number}", nested=True) as run:
        trial.set_user_attr("mlflow_run_id", run.info.run_id)
        mlflow.log_params(selected)
        mlflow.set_tag("trial_number", trial.number)
        try:
            for fold in folds:
                result = train_xgboost(
                    fold.train,
                    fold.train_labels,
                    spec,
                    plan,
                    model_config,
                    positive_weight_fraction=float(
                        selected["positive_weight_fraction"]
                    ),
                    validation=(fold.evaluation, fold.evaluation_labels),
                )
                measured = _fold_result(fold, result, spec, plan)
                fold_results.append(measured)
                mlflow.log_metrics(
                    {
                        f"fold_{fold.number}_{key}": value
                        for key, value in measured.items()
                        if key != "fold" and isinstance(value, (int, float))
                    }
                )
                mean_ap = statistics.mean(
                    item["evaluation_ap"] for item in fold_results
                )
                trial.report(mean_ap, step=fold.number)
                if trial.should_prune():
                    mlflow.set_tag("trial_status", "pruned")
                    raise optuna.TrialPruned(f"Pruned after fold {fold.number}")
            scores = [item["evaluation_ap"] for item in fold_results]
            mean_ap = statistics.mean(scores)
            std_ap = statistics.pstdev(scores)
            mean_gap = statistics.mean(item["ap_gap"] for item in fold_results)
            trial.set_user_attr("mean_fold_ap", mean_ap)
            trial.set_user_attr("std_fold_ap", std_ap)
            trial.set_user_attr("mean_ap_gap", mean_gap)
            mlflow.log_metrics(
                {
                    "mean_fold_ap": mean_ap,
                    "std_fold_ap": std_ap,
                    "mean_ap_gap": mean_gap,
                }
            )
            mlflow.set_tag("trial_status", "complete")
            return mean_ap
        finally:
            trial.set_user_attr("fold_results", fold_results)
            trial.set_user_attr("runtime_seconds", time.perf_counter() - started)
            trial.set_user_attr("peak_rss_mb", _peak_rss_mb())
