"""Read-only Phase 5E comparison of frozen offline XGBoost candidates."""

from __future__ import annotations

import json
import math
import platform
import resource
import time
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import optuna
from mlflow.entities import Run

from fraud_detection.features.assembly import AssembledFeatures, ModelFeatureConfig
from fraud_detection.models.ablation_data import (
    _expanded_data,
    load_ablation_specs,
    subset_features,
)
from fraud_detection.models.comparative_artifacts import (
    _check_metrics,
    _summary_candidates,
    validate_manifest,
)
from fraud_detection.models.evaluation import evaluate_binary
from fraud_detection.models.temporal_evaluation import _plot_temporal, _temporal_report
from fraud_detection.models.training import BaselineData
from fraud_detection.models.xgboost import (
    XGBoostTrainingError,
    load_model,
    predict_proba,
)
from fraud_detection.splitting.pipeline import sha256


def _audit_study(root: Path) -> dict[str, Any]:
    study = optuna.load_study(
        study_name="phase5d_expanded_xgboost",
        storage=f"sqlite:///{(root / 'models/xgboost/phase5d/optuna.db').resolve()}",
    )
    groups: dict[str, list[int]] = {}
    for trial in study.trials:
        key = json.dumps(trial.params, sort_keys=True)
        groups.setdefault(key, []).append(trial.number)
    repeats = [numbers for numbers in groups.values() if len(numbers) > 1]
    return {
        "sampler_seed": 42,
        "attempted": len(study.trials),
        "distinct_parameter_sets": len(groups),
        "repeated_trial_numbers": repeats,
        "states": {
            state: sum(trial.state.name == state for trial in study.trials)
            for state in ("COMPLETE", "PRUNED", "FAIL")
        },
        "resumption_note": (
            "A new seed-42 TPE sampler was constructed on resume. "
            "Its in-memory RNG state was not restored. Persist sampler state "
            "or guard duplicates in future studies."
        ),
        "round_limit_note": (
            "Two selected-trial folds reached the 500-round cap. "
            "The median rule selected 500; the unconstrained optimum is unknown."
        ),
    }


def _candidate_features(
    record: dict[str, Any],
    baseline: BaselineData,
    expanded_train: AssembledFeatures,
    expanded_valid: AssembledFeatures,
    configs: dict[str, ModelFeatureConfig],
    ablations: dict[str, ModelFeatureConfig],
) -> tuple[ModelFeatureConfig, AssembledFeatures, AssembledFeatures]:
    name = record["model_id"]
    if name.startswith("phase5b_") or name == "regularized_challenger":
        return configs["xgboost_baseline"], baseline.train, baseline.validation
    if name.startswith("phase5c_without_"):
        spec = ablations[record["removed_feature"]]
        return (
            spec,
            subset_features(expanded_train, configs["xgboost_expanded"], spec),
            subset_features(expanded_valid, configs["xgboost_expanded"], spec),
        )
    return configs["xgboost_expanded"], expanded_train, expanded_valid


def _verify_run(
    client: mlflow.tracking.MlflowClient,
    record: dict[str, Any],
    spec: ModelFeatureConfig,
    model_path: Path,
    train_hash: str,
    valid_hash: str,
) -> Run:
    name = record["model_id"]
    run = client.get_run(record["mlflow_run_id"])
    if run.info.status != "FINISHED" or run.data.params.get("seed", "42") != "42":
        raise XGBoostTrainingError(f"{name}: MLflow run or seed changed")
    for key, expected in (
        ("training_sha256", train_hash),
        ("validation_sha256", valid_hash),
    ):
        logged = run.data.params.get(key) or run.data.tags.get(key)
        if logged != expected:
            raise XGBoostTrainingError(f"{name}: MLflow {key} differs")
    if name != "phase5d_optimized" and str(
        record["best_iteration"]
    ) != run.data.params.get("best_iteration"):
        raise XGBoostTrainingError(f"{name}: best iteration differs from MLflow")
    artifact_name = (
        "selected_model.json" if name == "phase5d_optimized" else "model.json"
    )
    logged_model = Path(
        client.download_artifacts(record["mlflow_run_id"], f"model/{artifact_name}")
    )
    logged_schema = json.loads(
        Path(
            client.download_artifacts(record["mlflow_run_id"], "feature_schema.json")
        ).read_text()
    )
    if (
        sha256(logged_model) != sha256(model_path)
        or logged_schema.get("feature_names") != list(spec.candidates)
        or logged_schema.get("training_sha256") != train_hash
    ):
        raise XGBoostTrainingError(f"{name}: MLflow model or schema differs")
    return run


def run_comparison(root: Path) -> dict[str, Any]:
    """Verify saved experiment evidence and write ignored comparison artifacts."""
    started = time.perf_counter()
    candidates, train_hash, valid_hash = _summary_candidates(root)
    baseline, expanded_train, expanded_valid, _, plan, configs = _expanded_data(root)
    if (baseline.training_sha256, baseline.validation_sha256) != (
        train_hash,
        valid_hash,
    ):
        raise XGBoostTrainingError("Loaded feature lineage differs from summaries")
    ablations = load_ablation_specs(
        root / "configs/models/xgboost_ablation.yaml", configs["xgboost_expanded"], plan
    )
    mlflow.set_tracking_uri(
        f"sqlite:///{(root / 'models/xgboost/phase5b/mlflow.db').resolve()}"
    )
    client = mlflow.tracking.MlflowClient()
    output = root / "models/xgboost/phase5e"
    output.mkdir(parents=True, exist_ok=True)
    comparisons, manifests, temporal_predictions = [], [], {}
    for record in candidates:
        name = record["model_id"]
        spec, train, valid = _candidate_features(
            record, baseline, expanded_train, expanded_valid, configs, ablations
        )
        if record["feature_names"] != list(spec.candidates):
            raise XGBoostTrainingError(f"{name}: feature order differs from contract")
        path = root / record["model_path"]
        model = load_model(path, spec, plan)
        run = _verify_run(client, record, spec, path, train_hash, valid_hash)
        if (
            model.attr("best_iteration") is not None
            and name != "phase5d_optimized"
            and model.best_iteration != record["best_iteration"]
        ):
            raise XGBoostTrainingError(f"{name}: serialized best iteration changed")
        probabilities = predict_proba(model, valid, spec, plan)
        readback = load_model(path, spec, plan)
        if not np.array_equal(
            probabilities, predict_proba(readback, valid, spec, plan)
        ):
            raise XGBoostTrainingError(f"{name}: model readback predictions changed")
        validation = evaluate_binary(baseline.validation_labels, probabilities)
        training = evaluate_binary(
            baseline.train_labels, predict_proba(model, train, spec, plan)
        )
        if "validation" in record:
            _check_metrics(record["validation"], validation)
            _check_metrics(record["train"], training)
        else:
            if not math.isclose(
                record["validation_average_precision"],
                validation["average_precision"],
                abs_tol=1e-10,
            ):
                raise XGBoostTrainingError("Challenger validation AP changed")
        rounds = model.num_boosted_rounds()
        best_iteration = (
            model.best_iteration if model.attr("best_iteration") is not None else None
        )
        prediction_rounds = best_iteration + 1 if best_iteration is not None else rounds
        tree_nodes = sum(len(tree.splitlines()) for tree in model.get_dump())
        comparison = {
            "model_id": name,
            "mlflow_run_id": record["mlflow_run_id"],
            "feature_count": len(spec.candidates),
            "boosting_rounds": rounds,
            "prediction_rounds": prediction_rounds,
            "best_iteration": best_iteration,
            "tree_nodes": tree_nodes,
            "training_runtime_seconds": record["training_runtime_seconds"],
            "peak_rss_mb": record.get("peak_rss_mb"),
            "optimization_runtime_seconds": record.get("optimization_runtime_seconds"),
            "optimization_peak_rss_mb": record.get("optimization_peak_rss_mb"),
            "train": training,
            "validation": validation,
            "train_validation_ap_gap": training["average_precision"]
            - validation["average_precision"],
        }
        comparisons.append(comparison)
        manifest = {
            "model_id": name,
            "mlflow_run_id": record["mlflow_run_id"],
            "mlflow_artifact_uri": run.info.artifact_uri,
            "model_path": record["model_path"],
            "model_sha256": sha256(path),
            "feature_names": list(spec.candidates),
            "feature_types": list(valid.feature_types),
            "feature_dtypes": [str(dtype) for dtype in valid.values.dtypes],
            "training_sha256": train_hash,
            "validation_sha256": valid_hash,
            "seed": 42,
            "hyperparameters": dict(run.data.params),
            "boosting_rounds": rounds,
            "prediction_rounds": prediction_rounds,
            "best_iteration": best_iteration,
            "evaluation": {"train": training, "validation": validation},
            "preprocessing_artifacts": [
                "artifacts/feature_engineering/numerical/xgboost_fitted.json",
                "artifacts/feature_engineering/categorical/fitted_categories.json",
                "artifacts/feature_engineering/historical/historical_features.parquet"
                if len(spec.candidates) > 8
                else None,
            ],
            "versions": {
                "python": run.data.tags.get("python", "not_recorded"),
                "xgboost": run.data.tags.get("xgboost", "not_recorded"),
                "mlflow": run.data.tags.get("mlflow", "not_recorded"),
            },
            "git_commit": run.data.tags.get("git_commit", "not_recorded"),
            "limitations": [
                "Offline experimental feature availability is conditional",
                (
                    "Chronological validation informed earlier stopping or selection; "
                    "this is not an untouched test estimate"
                ),
            ],
        }
        manifest["preprocessing_artifacts"] = [
            {"path": item, "sha256": sha256(root / item)}
            for item in manifest["preprocessing_artifacts"]
            if item
        ]
        validate_manifest(manifest, root)
        manifests.append(manifest)
        if name in {"phase5c_expanded_unweighted", "phase5d_optimized"}:
            temporal_predictions[name] = probabilities
    if len(temporal_predictions) != 2:
        raise XGBoostTrainingError("Both temporal reference models are required")
    comparisons.sort(
        key=lambda item: item["validation"]["average_precision"], reverse=True
    )
    temporal = _temporal_report(root, baseline.validation_labels, temporal_predictions)
    audit = _audit_study(root)
    result = {
        "status": "offline_experimental_comparison",
        "training_sha256": train_hash,
        "validation_sha256": valid_hash,
        "threshold": 0.5,
        "ranking_metric": "validation_average_precision",
        "leading_experimental_reference": comparisons[0]["model_id"],
        "comparisons": comparisons,
        "temporal": temporal,
        "optimization_audit": audit,
        "runtime_seconds": time.perf_counter() - started,
        "peak_rss_mb": round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / (1024 * 1024 if platform.system() == "Darwin" else 1024),
            2,
        ),
    }
    (output / "comparison.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    (output / "artifact_manifest.json").write_text(
        json.dumps(manifests, indent=2, sort_keys=True) + "\n"
    )
    _plot_temporal(temporal, output / "temporal_performance.png")
    return result


if __name__ == "__main__":
    print(
        json.dumps(
            run_comparison(Path(__file__).resolve().parents[3])[
                "leading_experimental_reference"
            ]
        )
    )
