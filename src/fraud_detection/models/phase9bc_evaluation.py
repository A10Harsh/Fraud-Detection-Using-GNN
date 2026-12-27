"""Chronological calibration and operating-point selection from frozen predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import polars as pl
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
)

from fraud_detection.features.contracts import read_unique_yaml
from fraud_detection.models.phase9a_standalone import FEATURES
from fraud_detection.models.phase9bc_metrics import (
    apply_calibrator,
    calibration_metrics,
    final_metrics,
    fit_calibrators,
    operating_points,
)
from fraud_detection.splitting.pipeline import sha256

MODEL_NAMES = ("XGBoost", "E1", "E3", "E4")
COLUMNS = (
    "TransactionID",
    "TransactionDT",
    "isFraud",
    "raw_score",
    "fraud_probability",
)


def load_config(path: Path) -> dict[str, Any]:
    """Validate the explicit provisional split, constraint and cost policy."""
    config = read_unique_yaml(path)
    if (
        not isinstance(config, dict)
        or set(config)
        != {
            "version",
            "status",
            "calibration_fraction",
            "selection_fraction",
            "ece_bins",
            "constraints",
            "hypothetical_costs",
            "deployment_intent",
        }
        or config["version"] != 1
        or config["status"] != "provisional_offline_evaluation"
        or config["deployment_intent"] != "E4"
    ):
        raise ValueError("Phase 9B/C evaluation configuration changed")
    if (
        not 0 < config["calibration_fraction"] < 1
        or not 0 < config["selection_fraction"] < 1
        or config["calibration_fraction"] + config["selection_fraction"] >= 1
        or type(config["ece_bins"]) is not int
        or config["ece_bins"] < 2
    ):
        raise ValueError("Invalid chronological fractions or calibration bins")
    constraints = config["constraints"]
    if set(constraints) != {
        "max_false_positive_rate",
        "max_review_rate",
        "min_recall_for_precision",
    } or any(not 0 < value <= 1 for value in constraints.values()):
        raise ValueError("Invalid shared operating constraints")
    costs = config["hypothetical_costs"]
    if set(costs) != {"review_per_alert", "missed_fraud"} or any(
        type(value) not in (int, float) or not np.isfinite(value) or value < 0
        for value in costs.values()
    ):
        raise ValueError("Hypothetical costs must be finite nonnegative numbers")
    return config


def load_aligned_predictions(
    directory: Path, validation_split: Path
) -> tuple[dict[str, dict[str, np.ndarray]], dict]:
    """Accept only complete, aligned full-validation scores with verified lineage."""
    evidence = json.loads((directory / "evidence.json").read_text())
    if (
        evidence.get("full_validation") is not True
        or evidence.get("metric_reproduction_status") != "within_1e-6"
        or evidence.get("rows") != 88581
    ):
        raise ValueError("Verified full-validation Phase 9A predictions are required")
    expected = pl.read_parquet(
        validation_split, columns=["TransactionID", "TransactionDT", "isFraud"]
    )
    recorded_metrics = json.loads((directory / "metrics.json").read_text())
    if expected.height != 88581:
        raise ValueError("Chronological validation split row count changed")
    predictions = {}
    hashes = {}
    for name in MODEL_NAMES:
        path = directory / f"{name.lower()}_validation.parquet"
        frame = pl.read_parquet(path)
        if frame.columns != list(COLUMNS) or frame.height != expected.height:
            raise ValueError(f"{name} prediction schema or row count changed")
        for column in COLUMNS[:3]:
            if not frame[column].equals(expected[column]):
                raise ValueError(f"{name} {column} is not aligned with validation")
        scores = frame["raw_score"].to_numpy()
        probability = frame["fraud_probability"].to_numpy()
        if (
            not np.isfinite(scores).all()
            or not np.isfinite(probability).all()
            or np.any((probability < 0) | (probability > 1))
            or not np.allclose(
                probability, 1 / (1 + np.exp(-np.clip(scores, -80, 80))), atol=2e-6
            )
        ):
            raise ValueError(f"{name} scores and probabilities disagree")
        labels = expected["isFraud"].to_numpy()
        if (
            abs(
                average_precision_score(labels, probability)
                - recorded_metrics[name]["average_precision"]
            )
            > 1e-9
            or abs(
                roc_auc_score(labels, probability) - recorded_metrics[name]["roc_auc"]
            )
            > 1e-9
        ):
            raise ValueError(f"{name} saved scores differ from Phase 9A metrics")
        predictions[name] = {"raw": scores, "probability": probability}
        hashes[name] = sha256(path)
    times = expected["TransactionDT"].to_numpy()
    if np.any(times[1:] < times[:-1]):
        raise ValueError("Validation predictions are not chronological")
    return predictions, {
        "ids": expected["TransactionID"].to_numpy(),
        "times": times,
        "labels": expected["isFraud"].to_numpy(),
        "hashes": hashes,
        "phase9a_evidence_sha256": sha256(directory / "evidence.json"),
        "phase9a": evidence,
    }


def chronological_slices(
    times: np.ndarray, first_fraction: float, second_fraction: float
) -> dict[str, slice]:
    """Use the closest complete-timestamp boundaries; never split a tied group."""
    if times.ndim != 1 or len(times) < 6 or np.any(times[1:] < times[:-1]):
        raise ValueError("Ordered offsets with enough timestamp groups are required")
    boundaries = np.flatnonzero(times[1:] != times[:-1]) + 1
    if len(boundaries) < 2:
        raise ValueError("At least three distinct offsets are required")
    first = int(boundaries[np.argmin(abs(boundaries - first_fraction * len(times)))])
    second = int(
        boundaries[
            np.argmin(abs(boundaries - (first_fraction + second_fraction) * len(times)))
        ]
    )
    if not 0 < first < second < len(times):
        raise ValueError("Chronological calibration splits overlap or are empty")
    return {
        "calibration_fit": slice(0, first),
        "threshold_selection": slice(first, second),
        "final_comparison": slice(second, len(times)),
    }


def run(root: Path, predictions_dir: Path, output: Path, config_path: Path) -> dict:
    """Fit, select and freeze using only ordered validation predictions."""
    config = load_config(config_path)
    predictions, source = load_aligned_predictions(
        predictions_dir, root / "data/splits/validation.parquet"
    )
    slices = chronological_slices(
        source["times"], config["calibration_fraction"], config["selection_fraction"]
    )
    labels = source["labels"]
    for part in slices.values():
        if len(np.unique(labels[part])) != 2:
            raise ValueError("Every chronological subset must retain both classes")
    results = {}
    calibrators = {}
    for name in MODEL_NAMES:
        raw = predictions[name]["raw"]
        probability = predictions[name]["probability"]
        fit = slices["calibration_fit"]
        choice = slices["threshold_selection"]
        final = slices["final_comparison"]
        options = fit_calibrators(raw[fit], probability[fit], labels[fit])
        tuning = {
            method: calibration_metrics(
                labels[choice],
                apply_calibrator(calibrator, raw[choice], probability[choice]),
                config["ece_bins"],
            )
            for method, calibrator in options.items()
        }
        selected_method = min(options, key=lambda method: tuning[method]["brier"])
        selected_calibrator = options[selected_method]
        selected_probability = apply_calibrator(
            selected_calibrator, raw[choice], probability[choice]
        )
        thresholds = operating_points(labels[choice], selected_probability, config)
        selected = thresholds["min_hypothetical_cost"]
        if not selected["feasible"]:
            raise ValueError(f"{name} lacks a feasible cost operating point")
        final_probability = apply_calibrator(
            selected_calibrator, raw[final], probability[final]
        )
        metrics = final_metrics(
            labels[final], final_probability, selected["threshold"], config["ece_bins"]
        )
        confusion = metrics["confusion_matrix"]
        alerts = confusion["tp"] + confusion["fp"]
        metrics["review_rate"] = alerts / metrics["rows"]
        metrics["hypothetical_cost"] = (
            config["hypothetical_costs"]["review_per_alert"] * alerts
            + config["hypothetical_costs"]["missed_fraud"] * confusion["fn"]
        )
        metrics["meets_selection_constraints"] = (
            metrics["false_positive_rate"]
            <= config["constraints"]["max_false_positive_rate"]
            and metrics["review_rate"] <= config["constraints"]["max_review_rate"]
        )
        final_calibration = {
            method: calibration_metrics(
                labels[final],
                apply_calibrator(calibrator, raw[final], probability[final]),
                config["ece_bins"],
            )
            for method, calibrator in options.items()
        }
        # Report the same final period before calibration; no refit or reselection.
        uncalibrated = final_metrics(
            labels[final], probability[final], selected["threshold"], config["ece_bins"]
        )
        results[name] = {
            "calibration_tuning": tuning,
            "calibration_options": options,
            "selected_calibration": selected_method,
            "threshold_candidates": thresholds,
            "selected_operating_point": selected,
            "final_selected": metrics,
            "final_calibration_methods_descriptive": final_calibration,
            "final_uncalibrated_at_selected_threshold": uncalibrated,
            "final_rank_uncalibrated": {
                "average_precision": float(
                    average_precision_score(labels[final], probability[final])
                ),
                "roc_auc": float(roc_auc_score(labels[final], probability[final])),
            },
        }
        calibrators[name] = selected_calibrator
    bounds = {
        name: {
            "rows": part.stop - part.start,
            "min_offset": int(source["times"][part.start]),
            "max_offset": int(source["times"][part.stop - 1]),
            "fraud_count": int(labels[part].sum()),
        }
        for name, part in slices.items()
    }
    output.mkdir(parents=True, exist_ok=True)
    summary = {
        "version": 1,
        "candidate_intent": "E4",
        "promotion_status": "not_approved",
        "config_sha256": sha256(config_path),
        "source_prediction_sha256": source["hashes"],
        "phase9a_evidence_sha256": source["phase9a_evidence_sha256"],
        "chronological_subsets": bounds,
        "models": results,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    e4_source = source["phase9a"]["provenance"]["E4"]
    preprocessing_path = root / "artifacts/kaggle_training/fraud_preprocessed.zip"
    if sha256(preprocessing_path) != source["phase9a"]["preprocessing_archive_sha256"]:
        raise ValueError("Frozen preprocessing archive changed after Phase 9A")
    with zipfile.ZipFile(preprocessing_path) as archive:
        manifest_bytes = archive.read("manifest.json")
    if (
        hashlib.sha256(manifest_bytes).hexdigest()
        != source["phase9a"]["preprocessing_manifest_sha256"]
    ):
        raise ValueError("Frozen preprocessing manifest changed after Phase 9A")
    preprocessing = json.loads(manifest_bytes)
    frozen = {
        "version": 1,
        "status": "intended_candidate_not_promoted",
        "model": "E4",
        "model_reference": {
            "archive": e4_source["archive"],
            "archive_sha256": e4_source["archive_sha256"],
            "checkpoint_member": "E4/best.pt",
            "checkpoint_sha256": e4_source["checkpoint_sha256"],
        },
        "feature_contract": {
            "names": list(FEATURES),
            "dimensions": len(FEATURES),
            "entity_columns": preprocessing["entities"],
            "entity_counts": preprocessing["entity_counts"],
            "missing_or_unseen_code": preprocessing["missing_or_unseen_code"],
            "vocabularies_sha256": preprocessing["sha256"]["vocabularies.json"],
            "preprocessing_manifest_sha256": source["phase9a"][
                "preprocessing_manifest_sha256"
            ],
            "preprocessing_archive_sha256": source["phase9a"][
                "preprocessing_archive_sha256"
            ],
        },
        "inference": {
            "architecture": "standalone_v1_clean_discriminator",
            "batch_size": 256,
            "fanout": 5,
            "rng_seed": 1041,
            "time_rule": "strictly_earlier_raw_offset",
            "seed_components": "disconnected",
            "validation_max_offset": int(source["times"][-1]),
            "ece_bins": config["ece_bins"],
        },
        "calibrator": calibrators["E4"],
        "threshold": results["E4"]["selected_operating_point"]["threshold"],
        "selection_provenance": {
            "configuration_sha256": sha256(config_path),
            "e4_validation_prediction_sha256": source["hashes"]["E4"],
            "phase9a_evidence_sha256": source["phase9a_evidence_sha256"],
            "subsets": bounds,
        },
        "hypothetical_costs": config["hypothetical_costs"],
        "constraints": config["constraints"],
    }
    frozen_path = output / "e4_frozen_inference.json"
    frozen_path.write_text(json.dumps(frozen, indent=2, sort_keys=True) + "\n")
    (output / "e4_frozen_inference.sha256").write_text(sha256(frozen_path) + "\n")
    run_ids = _log_mlflow(predictions_dir, output, summary, source["phase9a"], results)
    (output / "mlflow_runs.json").write_text(
        json.dumps(run_ids, indent=2, sort_keys=True) + "\n"
    )
    return summary


def _log_mlflow(
    predictions_dir: Path,
    output: Path,
    summary: dict,
    phase9a: dict,
    results: dict,
) -> dict[str, str]:
    """Append comparative runs with observed source run IDs; never invent Kaggle IDs."""
    db = predictions_dir / "mlflow.db"
    mlflow.set_tracking_uri(f"sqlite:///{db.resolve()}")
    experiment = mlflow.set_experiment("phase9bc_chronological_comparison")
    client = mlflow.tracking.MlflowClient()
    run_ids = {}
    for name in MODEL_NAMES:
        matches = client.search_runs(
            [experiment.experiment_id],
            filter_string=(
                f"params.config_sha256 = '{summary['config_sha256']}' "
                f"and tags.model = '{name}'"
            ),
            order_by=["attributes.start_time DESC"],
            max_results=1,
        )
        prior_id = matches[0].info.run_id if matches else None
        with mlflow.start_run(
            run_id=prior_id, run_name=None if prior_id else f"{name}_final_comparison"
        ) as active:
            result = results[name]
            mlflow.set_tags(
                {
                    "model": name,
                    "split": "validation_final_chronological_subset",
                    "candidate_intent": "E4"
                    if name == "E4"
                    else "benchmark_or_baseline",
                    "promotion_status": "not_approved",
                    "phase9a_local_run_id": phase9a["local_mlflow_runs"][name],
                }
            )
            mlflow.log_params(
                {
                    "calibration": result["selected_calibration"],
                    "selected_threshold": result["selected_operating_point"][
                        "threshold"
                    ],
                    "config_sha256": summary["config_sha256"],
                    "prediction_sha256": summary["source_prediction_sha256"][name],
                }
            )
            mlflow.log_metrics(
                {
                    key: float(value)
                    for key, value in result["final_selected"].items()
                    if isinstance(value, (int, float))
                }
            )
            mlflow.log_dict(result, "comparison.json")
            if name == "E4":
                mlflow.log_artifact(
                    str(output / "e4_frozen_inference.json"),
                    artifact_path="frozen_candidate",
                )
                mlflow.log_artifact(
                    str(output / "summary.json"), artifact_path="comparison"
                )
            run_ids[name] = active.info.run_id
    return run_ids


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 9B/C chronological comparison")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--predictions", type=Path, default=Path("models/phase9a/full_validation")
    )
    parser.add_argument(
        "--config", type=Path, default=Path("configs/models/phase9bc_evaluation.yaml")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("models/phase9bc/evaluation")
    )
    args = parser.parse_args()
    root = args.root.resolve()

    def resolve(path: Path) -> Path:
        return path if path.is_absolute() else root / path

    result = run(
        root, resolve(args.predictions), resolve(args.output), resolve(args.config)
    )
    print(
        json.dumps(
            {
                "candidate_intent": result["candidate_intent"],
                "subsets": result["chronological_subsets"],
                "e4_final": result["models"]["E4"]["final_selected"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
