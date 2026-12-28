"""Read verified Phase 9 evidence and expose aggregate curves, never raw predictions."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

from fraud_detection.models.phase9bc_metrics import apply_calibrator
from fraud_detection.models.phase14_bundle import FROZEN_E4_SHA256


def sha256(path: Path) -> str:
    """Hash aggregate evidence without importing ingestion/training dependencies."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _bounded_xy(x: np.ndarray, y: np.ndarray, limit: int = 200) -> dict:
    positions = np.unique(np.linspace(0, len(x) - 1, min(limit, len(x)), dtype=int))
    return {"x": x[positions].tolist(), "y": y[positions].tolist()}


def performance_report(root: Path) -> dict:
    """Use Phase 9's final chronological comparison third and recorded calibrators."""
    directory = root / "models/phase9bc/evaluation"
    summary_path = directory / "summary.json"
    if not summary_path.exists():
        return {
            "available": False,
            "reason": "Verified Phase 9 evidence is not installed",
        }
    if any(importlib.util.find_spec(name) is None for name in ("polars", "sklearn")):
        return {
            "available": False,
            "reason": "Offline performance evidence needs the native environment",
        }
    summary = json.loads(summary_path.read_text())
    evidence_path = root / "models/phase9a/full_validation/evidence.json"
    if sha256(evidence_path) != summary["phase9a_evidence_sha256"]:
        raise ValueError("Phase 9 evaluation provenance changed")
    models = {}
    for name, record in summary["models"].items():
        prediction = (
            root / f"models/phase9a/full_validation/{name.lower()}_validation.parquet"
        )
        item = {
            "metrics": record["final_selected"],
            "calibration": record["selected_calibration"],
            "operating_point": record["selected_operating_point"],
            "curves_available": False,
        }
        if prediction.exists():
            if sha256(prediction) != summary["source_prediction_sha256"][name]:
                raise ValueError(f"Verified {name} prediction checksum changed")
            # Restricted offline curves use the native evidence environment.
            import polars as pl
            from sklearn.calibration import calibration_curve
            from sklearn.metrics import precision_recall_curve, roc_curve

            frame = pl.read_parquet(prediction)
            split = summary["chronological_subsets"]["final_comparison"]
            frame = frame.filter(
                pl.col("TransactionDT").is_between(
                    split["min_offset"], split["max_offset"]
                )
            )
            if frame.height != split["rows"]:
                raise ValueError("Verified comparison-period row alignment changed")
            labels, raw, probabilities = (
                frame[column].to_numpy()
                for column in ("isFraud", "raw_score", "fraud_probability")
            )
            method = record["selected_calibration"]
            calibrated = apply_calibrator(
                record["calibration_options"][method], raw, probabilities
            )
            fpr, tpr, _ = roc_curve(labels, calibrated)
            precision, recall, _ = precision_recall_curve(labels, calibrated)
            observed, predicted = calibration_curve(labels, calibrated, n_bins=10)
            item.update(
                {
                    "curves_available": True,
                    "roc": _bounded_xy(fpr, tpr),
                    "precision_recall": _bounded_xy(recall, precision),
                    "calibration_curve": {
                        "x": predicted.tolist(),
                        "y": observed.tolist(),
                    },
                }
            )
        models[name] = item
    frozen_path = directory / "e4_frozen_inference.json"
    if sha256(frozen_path) != FROZEN_E4_SHA256:
        raise ValueError("Frozen E4 configuration changed")
    frozen = json.loads(frozen_path.read_text())
    e4 = summary["models"]["E4"]
    if (
        e4["selected_calibration"] != "platt"
        or e4["calibration_options"]["platt"] != frozen["calibrator"]
        or e4["final_selected"]["threshold"] != frozen["threshold"]
    ):
        raise ValueError("Displayed E4 operating point differs from the frozen model")
    heldout_path = root / "models/phase9d/heldout/evaluation/metrics.json"
    heldout = json.loads(heldout_path.read_text()) if heldout_path.exists() else None
    if heldout is not None and heldout["frozen_config_sha256"] != sha256(
        directory / "e4_frozen_inference.json"
    ):
        raise ValueError(
            "Held-out evidence is not associated with the frozen candidate"
        )
    benchmarks = {}
    for name, path in (
        ("api", root / "artifacts/phase15/benchmark.json"),
        ("inference", root / "models/phase9a/full_validation/evidence.json"),
    ):
        if path.exists():
            value = json.loads(path.read_text())
            benchmarks[name] = (
                value
                if name == "api"
                else {
                    "graph_inference_seconds": value.get("graph_inference_seconds"),
                    "population": "88581_validation_transactions",
                }
            )
    return {
        "available": True,
        "models": models,
        "heldout": heldout,
        "frozen": {
            key: frozen[key] for key in ("calibrator", "threshold", "constraints")
        },
        "validation_population": summary["chronological_subsets"]["final_comparison"],
        "benchmarks": benchmarks,
        "status": "experimental_not_approved",
        "source_summary_sha256": sha256(summary_path),
    }
