"""Explicitly guarded evaluation of future E4 held-out predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlflow
import numpy as np
import polars as pl

from fraud_detection.models.phase9bc_evaluation import COLUMNS
from fraud_detection.models.phase9bc_metrics import apply_calibrator, final_metrics
from fraud_detection.splitting.pipeline import sha256


def evaluate_heldout(
    config_path: Path,
    expected_config_sha256: str,
    predictions_path: Path,
    prediction_provenance_path: Path,
    heldout_split_path: Path,
    output: Path,
    tracking_db: Path,
) -> dict:
    """Evaluate only after an owner supplies frozen config and held-out scores."""
    actual_hash = sha256(config_path)
    sidecar = config_path.with_suffix(".sha256")
    if (
        actual_hash != expected_config_sha256
        or not sidecar.is_file()
        or sidecar.read_text().strip() != actual_hash
    ):
        raise ValueError("Frozen E4 configuration checksum changed")
    config = json.loads(config_path.read_text())
    if (
        config.get("version") != 1
        or config.get("status") != "intended_candidate_not_promoted"
        or config.get("model") != "E4"
        or config.get("inference", {}).get("time_rule") != "strictly_earlier_raw_offset"
        or not 0 < config.get("threshold", 0) < 1
    ):
        raise ValueError("Frozen E4 inference contract is invalid")
    if (
        sha256(predictions_path)
        == config["selection_provenance"]["e4_validation_prediction_sha256"]
    ):
        raise ValueError("Validation predictions cannot be reused as held-out scores")
    provenance = json.loads(prediction_provenance_path.read_text())
    expected = {
        "model": "E4",
        "frozen_config_sha256": actual_hash,
        "checkpoint_sha256": config["model_reference"]["checkpoint_sha256"],
        "preprocessing_manifest_sha256": config["feature_contract"][
            "preprocessing_manifest_sha256"
        ],
        "time_rule": config["inference"]["time_rule"],
        "prediction_sha256": sha256(predictions_path),
    }
    if any(provenance.get(key) != value for key, value in expected.items()):
        raise ValueError("Held-out prediction provenance does not match frozen E4")
    predictions = pl.read_parquet(predictions_path)
    heldout = pl.read_parquet(
        heldout_split_path, columns=["TransactionID", "TransactionDT", "isFraud"]
    )
    if predictions.columns != list(COLUMNS) or predictions.height != heldout.height:
        raise ValueError("Held-out prediction schema or row count differs")
    for column in COLUMNS[:3]:
        if not predictions[column].equals(heldout[column]):
            raise ValueError(f"Held-out {column} alignment failed")
    times = predictions["TransactionDT"].to_numpy()
    labels = predictions["isFraud"].to_numpy()
    raw = predictions["raw_score"].to_numpy()
    probability = predictions["fraud_probability"].to_numpy()
    if (
        not len(times)
        or times[0] <= config["inference"]["validation_max_offset"]
        or np.any(times[1:] < times[:-1])
        or len(np.unique(predictions["TransactionID"].to_numpy())) != len(times)
        or not np.isin(labels, [0, 1]).all()
        or len(np.unique(labels)) != 2
        or not np.isfinite(raw).all()
        or not np.isfinite(probability).all()
        or np.any((probability < 0) | (probability > 1))
    ):
        raise ValueError("Held-out rows, chronology, labels or scores are invalid")
    calibrated = apply_calibrator(config["calibrator"], raw, probability)
    metrics = final_metrics(
        labels,
        calibrated,
        config["threshold"],
        bins=config["inference"]["ece_bins"],
    )
    confusion = metrics["confusion_matrix"]
    alerts = confusion["tp"] + confusion["fp"]
    metrics["review_rate"] = alerts / metrics["rows"]
    metrics["hypothetical_cost"] = (
        config["hypothetical_costs"]["review_per_alert"] * alerts
        + config["hypothetical_costs"]["missed_fraud"] * confusion["fn"]
    )
    metrics["meets_frozen_constraints"] = (
        metrics["false_positive_rate"]
        <= config["constraints"]["max_false_positive_rate"]
        and metrics["review_rate"] <= config["constraints"]["max_review_rate"]
    )
    result = {
        "model": "E4",
        "split": "held_out",
        "frozen_config_sha256": actual_hash,
        "prediction_sha256": sha256(predictions_path),
        "prediction_provenance_sha256": sha256(prediction_provenance_path),
        "heldout_split_sha256": sha256(heldout_split_path),
        "metrics": metrics,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    mlflow.set_tracking_uri(f"sqlite:///{tracking_db.resolve()}")
    mlflow.set_experiment("phase9bc_manual_heldout")
    with mlflow.start_run(run_name="E4_frozen_heldout"):
        mlflow.set_tags(
            {"model": "E4", "split": "held_out", "promotion_status": "not_approved"}
        )
        mlflow.log_params(
            {
                "frozen_config_sha256": actual_hash,
                "prediction_sha256": result["prediction_sha256"],
                "heldout_split_sha256": result["heldout_split_sha256"],
            }
        )
        mlflow.log_metrics(
            {
                key: float(value)
                for key, value in metrics.items()
                if isinstance(value, (int, float))
            }
        )
        mlflow.log_artifact(str(output / "metrics.json"))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Manual frozen E4 held-out evaluation")
    parser.add_argument("--execute-held-out", action="store_true", required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--prediction-provenance", type=Path, required=True)
    parser.add_argument("--held-out-split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tracking-db", type=Path, required=True)
    args = parser.parse_args()
    if not args.execute_held_out:
        parser.error("--execute-held-out is required")
    result = evaluate_heldout(
        args.config,
        args.config_sha256,
        args.predictions,
        args.prediction_provenance,
        args.held_out_split,
        args.output,
        args.tracking_db,
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
