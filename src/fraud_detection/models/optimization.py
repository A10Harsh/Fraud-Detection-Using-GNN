"""Resume Phase 5D Optuna study and assess the selected XGBoost model."""

from __future__ import annotations

import json
import statistics
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import optuna

from fraud_detection.features.contracts import load_contract
from fraud_detection.features.preprocessing import load_preprocessing_plan
from fraud_detection.models.ablation_data import _expanded_data
from fraud_detection.models.evaluation import evaluate_binary
from fraud_detection.models.optimization_plots import save_optimization_plots
from fraud_detection.models.optimization_trial import (
    OptimizationConfig,
    _objective,
    _peak_rss_mb,
    load_optimization_config,
    selected_rounds,
    training_config,
)
from fraud_detection.models.temporal_cv import prepare_temporal_folds
from fraud_detection.models.xgboost import (
    XGBoostConfig,
    XGBoostTrainingError,
    load_model,
    load_xgboost_config,
    predict_proba,
    save_model,
    train_xgboost,
)
from fraud_detection.splitting.pipeline import sha256


def _study(root: Path, config: OptimizationConfig, source_hash: str) -> optuna.Study:
    output = root / "models/xgboost/phase5d"
    output.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(
        study_name="phase5d_expanded_xgboost",
        storage=f"sqlite:///{(output / 'optuna.db').resolve()}",
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=config.seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
        load_if_exists=True,
    )
    config_hash = sha256(root / "configs/models/xgboost_optimization.yaml")
    if study.user_attrs and (
        study.user_attrs.get("config_sha256") != config_hash
        or study.user_attrs.get("training_sha256") != source_hash
    ):
        raise XGBoostTrainingError(
            "Resumed study configuration or training split changed"
        )
    study.set_user_attr("config_sha256", config_hash)
    study.set_user_attr("training_sha256", source_hash)
    if not study.trials:
        # Existing exact Phase 5C runs remain separate references. These first
        # two trials approximate their zero-L1 parameters at the search floor.
        reference = {
            "max_depth": 3,
            "learning_rate": 0.1,
            "min_child_weight": 1.0,
            "subsample": 1.0,
            "colsample_bytree": 1.0,
            "gamma": 0.0,
            "reg_alpha": 0.00001,
            "reg_lambda": 1.0,
        }
        for fraction in (0.0, 1.0):
            study.enqueue_trial({**reference, "positive_weight_fraction": fraction})
    return study


def _counts(study: optuna.Study) -> dict[str, int]:
    return {
        state.name.lower(): sum(trial.state == state for trial in study.trials)
        for state in (
            optuna.trial.TrialState.COMPLETE,
            optuna.trial.TrialState.PRUNED,
            optuna.trial.TrialState.FAIL,
        )
    }


def _reference_runs(root: Path, training_sha256: str) -> dict[str, dict[str, Any]]:
    """Keep Phase 5B/C comparison runs tied to the same chronological split."""
    references = {}
    validation_hash: str | None = None
    for phase in ("phase5b", "phase5c"):
        summary = json.loads(
            (root / f"models/xgboost/{phase}/summary.json").read_text()
        )
        if summary["training_sha256"] != training_sha256 or (
            validation_hash is not None
            and summary["validation_sha256"] != validation_hash
        ):
            raise XGBoostTrainingError("Phase 5B/C reference lineage differs")
        validation_hash = summary["validation_sha256"]
        names = (
            ("unweighted", "class_weighted")
            if phase == "phase5b"
            else ("expanded_unweighted", "expanded_class_weighted")
        )
        for name in names:
            result = summary["experiments"][name]
            references[f"{phase}_{name}"] = {
                "mlflow_run_id": result["mlflow_run_id"],
                "validation_ap": result["validation"]["average_precision"],
            }
    return references


def _advance_trials(
    study: optuna.Study,
    config: OptimizationConfig,
    initial_terminal: int,
    pilot_only: bool,
    objective: Callable[[optuna.Trial], float],
) -> tuple[dict[str, int], dict[str, int]]:
    """Run pilot first, then the remaining sequential trials if it succeeded."""
    if initial_terminal < config.pilot_trials:
        study.optimize(
            objective,
            n_trials=config.pilot_trials - initial_terminal,
            n_jobs=1,
            catch=(Exception,),
        )
    pilot_counts = study.user_attrs.get("pilot_counts") or _counts(study)
    if "pilot_counts" not in study.user_attrs:
        study.set_user_attr("pilot_counts", pilot_counts)
    pilot_ok = pilot_counts["complete"] >= 1 and pilot_counts["fail"] == 0
    if not pilot_only and pilot_ok:
        remaining = config.total_trials - sum(_counts(study).values())
        if remaining > 0:
            study.optimize(objective, n_trials=remaining, n_jobs=1, catch=(Exception,))
    return pilot_counts, _counts(study)


def _final_assessment(
    root: Path,
    study: optuna.Study,
    initial: XGBoostConfig,
) -> dict[str, Any]:
    best = study.best_trial
    rounds = selected_rounds(best.user_attrs["fold_results"])
    baseline, train, validation, schema, plan, configs = _expanded_data(root)
    spec = configs["xgboost_expanded"]
    config = training_config(initial, best.params, rounds, None)
    result = train_xgboost(
        train,
        baseline.train_labels,
        spec,
        plan,
        config,
        positive_weight_fraction=best.params["positive_weight_fraction"],
    )
    output = root / "models/xgboost/phase5d"
    model_path = output / "selected_model.json"
    save_model(result.booster, model_path)
    readback = load_model(model_path, spec, plan)
    probabilities = predict_proba(result.booster, validation, spec, plan)
    if not np.array_equal(
        probabilities, predict_proba(readback, validation, spec, plan)
    ):
        raise XGBoostTrainingError("Selected JSON model readback changed predictions")
    train_metrics = evaluate_binary(
        baseline.train_labels, predict_proba(readback, train, spec, plan)
    )
    validation_metrics = evaluate_binary(baseline.validation_labels, probabilities)
    with mlflow.start_run(run_name="selected_post_search", nested=True) as run:
        mlflow.log_params({**best.params, "selected_rounds": rounds})
        mlflow.log_metrics(
            {
                **{
                    f"train_{key}": value
                    for key, value in train_metrics.items()
                    if isinstance(value, (int, float))
                },
                **{
                    f"validation_{key}": value
                    for key, value in validation_metrics.items()
                    if isinstance(value, (int, float))
                },
                "train_validation_ap_gap": train_metrics["average_precision"]
                - validation_metrics["average_precision"],
                "training_runtime_seconds": result.runtime_seconds,
                "peak_rss_mb": _peak_rss_mb(),
            }
        )
        mlflow.set_tags(
            {
                "selected_trial": best.number,
                "training_sha256": baseline.training_sha256,
                "validation_sha256": baseline.validation_sha256,
            }
        )
        mlflow.log_dict(schema, "feature_schema.json")
        mlflow.log_artifact(str(model_path), artifact_path="model")
        run_id = run.info.run_id
    return {
        "selected_trial": best.number,
        "selected_params": best.params,
        "selected_rounds": rounds,
        "fold_mean_ap": best.value,
        "fold_std_ap": statistics.pstdev(
            item["evaluation_ap"] for item in best.user_attrs["fold_results"]
        ),
        "train": train_metrics,
        "validation": validation_metrics,
        "train_validation_ap_gap": train_metrics["average_precision"]
        - validation_metrics["average_precision"],
        "training_runtime_seconds": result.runtime_seconds,
        "peak_rss_mb": _peak_rss_mb(),
        "scale_pos_weight": result.scale_pos_weight or 1.0,
        "model_path": str(model_path.relative_to(root)),
        "model_sha256": sha256(model_path),
        "mlflow_run_id": run_id,
        "training_sha256": baseline.training_sha256,
        "validation_sha256": baseline.validation_sha256,
    }


def run_optimization(root: Path, *, pilot_only: bool = False) -> dict[str, Any]:
    """Resume a fixed study; assess original validation only after 30 trials."""
    started = time.perf_counter()
    config = load_optimization_config(root / "configs/models/xgboost_optimization.yaml")
    initial = load_xgboost_config(root / "configs/models/xgboost.yaml")
    folds, spec, source_hash = prepare_temporal_folds(root)
    references = _reference_runs(root, source_hash)
    plan = load_preprocessing_plan(
        root / "configs/features/preprocessing.yaml",
        load_contract(root / "configs/features/feature_contract.yaml"),
    )
    study = _study(root, config, source_hash)
    initial_terminal = sum(_counts(study).values())
    previous_runtime = float(study.user_attrs.get("cumulative_runtime_seconds", 0.0))
    mlflow.set_tracking_uri(
        f"sqlite:///{(root / 'models/xgboost/phase5b/mlflow.db').resolve()}"
    )
    mlflow.set_experiment("phase5d_xgboost_optimization")
    parent_id = study.user_attrs.get("parent_mlflow_run_id")
    if parent_id is None:
        with mlflow.start_run(run_name="temporal_cv_search") as parent:
            parent_id = parent.info.run_id
        study.set_user_attr("parent_mlflow_run_id", parent_id)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    with mlflow.start_run(run_id=parent_id):
        mlflow.set_tags(
            {
                "git_commit": commit,
                "training_sha256": source_hash,
                "feature_configuration": spec.name,
                "seed": config.seed,
                "phase5b_unweighted_run_id": references["phase5b_unweighted"][
                    "mlflow_run_id"
                ],
                "phase5c_expanded_unweighted_run_id": references[
                    "phase5c_expanded_unweighted"
                ]["mlflow_run_id"],
            }
        )
        mlflow.log_dict(
            {
                "config": {
                    "seed": config.seed,
                    "pilot_trials": config.pilot_trials,
                    "total_trials": config.total_trials,
                    "num_boost_round": config.num_boost_round,
                    "early_stopping_rounds": config.early_stopping_rounds,
                    "search_space": config.search_space,
                },
                "folds": [
                    {
                        "number": fold.number,
                        "train_end": fold.train_end,
                        "eval_end": fold.eval_end,
                        "train_max_offset": fold.train_max_offset,
                        "eval_min_offset": fold.eval_min_offset,
                        "train_sha256": fold.train_sha256,
                        "train_fraud_rate": float(fold.train_labels.mean()),
                        "eval_fraud_rate": float(fold.evaluation_labels.mean()),
                    }
                    for fold in folds
                ],
            },
            "study_contract.json",
        )

        def objective(trial: optuna.Trial) -> float:
            return _objective(trial, folds, initial, config, spec, plan)

        pilot_counts, counts = _advance_trials(
            study, config, initial_terminal, pilot_only, objective
        )
        target_met = sum(counts.values()) >= config.total_trials
        plots = (
            save_optimization_plots(study, root / "models/xgboost/phase5d/plots")
            if target_met
            else []
        )
        for plot in plots:
            mlflow.log_artifact(str(plot), artifact_path="plots")
        final_path = root / "models/xgboost/phase5d/selected_summary.json"
        final_existed = final_path.exists()
        if final_existed:
            final = json.loads(final_path.read_text())
        elif target_met and counts["complete"] > 0:
            final = _final_assessment(root, study, initial)
            final_path.write_text(json.dumps(final, indent=2, sort_keys=True) + "\n")
        else:
            final = None
        new_work = sum(counts.values()) > initial_terminal or (
            final is not None and not final_existed
        )
        cumulative_runtime = (
            previous_runtime + (time.perf_counter() - started)
            if new_work
            else previous_runtime
        )
        if new_work:
            study.set_user_attr("cumulative_runtime_seconds", cumulative_runtime)
        if final is not None:
            mlflow.log_artifact(str(final_path), artifact_path="selected")
        mlflow.log_metric("cumulative_runtime_seconds", cumulative_runtime)
        summary = {
            "status": "complete"
            if final is not None
            else "pilot_only"
            if pilot_only
            else "pilot_failed",
            "study_name": study.study_name,
            "study_db": "models/xgboost/phase5d/optuna.db",
            "parent_mlflow_run_id": parent_id,
            "training_sha256": source_hash,
            "references": references,
            "trial_counts": counts,
            "pilot_counts": pilot_counts,
            "total_runtime_seconds": cumulative_runtime,
            "peak_rss_mb": _peak_rss_mb(),
            "folds": [
                {
                    "number": fold.number,
                    "train_rows": fold.train_end,
                    "eval_rows": fold.eval_end - fold.train_end,
                    "train_max_offset": fold.train_max_offset,
                    "eval_min_offset": fold.eval_min_offset,
                    "train_fraud_rate": float(fold.train_labels.mean()),
                    "eval_fraud_rate": float(fold.evaluation_labels.mean()),
                }
                for fold in folds
            ],
            "plots": [str(path.relative_to(root)) for path in plots],
            "final": final,
        }
        (root / "models/xgboost/phase5d/summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n"
        )
    return summary


if __name__ == "__main__":
    print(json.dumps(run_optimization(Path.cwd()), indent=2, sort_keys=True))
