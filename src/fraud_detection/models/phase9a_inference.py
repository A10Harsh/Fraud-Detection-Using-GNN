"""Verified local inference for standalone Kaggle E1/E3/E4 and XGBoost."""

from __future__ import annotations

import argparse
import io
import json
import time
import zipfile
from pathlib import Path

import mlflow
import numpy as np
import polars as pl
import torch

from fraud_detection.features.assembly import AssembledFeatures
from fraud_detection.models.benchmark_data import benchmark_configuration
from fraud_detection.models.benchmark_pipeline import verify_benchmark_manifest
from fraud_detection.models.evaluation import evaluate_binary
from fraud_detection.models.phase9a_standalone import (
    ENTITIES,
    FEATURES,
    StandaloneData,
    StandaloneGenerator,
    StandaloneHGNN,
    load_data,
    make_batch,
    sha256,
)
from fraud_detection.models.xgboost import load_model, make_dmatrix
from fraud_detection.splitting.pipeline import sha256 as file_sha256

MODELS = ("XGBoost", "E1", "E3", "E4")
EXPECTED_ROWS = (413378, 88581)


def load_checkpoints(artifact_dir: Path, data: StandaloneData) -> tuple[dict, dict]:
    """Load trusted ZIP checkpoints with exact architecture and history checks."""
    checkpoints: dict = {}
    provenance: dict = {}
    baseline_hash = None
    for archive_name, names in (
        ("full_training.zip", ("E1", "E3")),
        ("e4_training.zip", ("E4",)),
    ):
        archive_path = artifact_dir / archive_name
        with zipfile.ZipFile(archive_path) as archive:
            required = {
                f"{name}/{file}"
                for name in names
                for file in ("best.pt", "latest.pt", "history.json")
            }
            if (
                not required.issubset(archive.namelist())
                or archive.testzip() is not None
            ):
                raise ValueError(f"Missing or corrupt training payload: {archive_name}")
            for name in names:
                payload = archive.read(f"{name}/best.pt")
                # weights_only rejects arbitrary pickle globals in external checkpoints.
                checkpoint = torch.load(
                    io.BytesIO(payload), map_location="cpu", weights_only=True
                )
                latest_payload = archive.read(f"{name}/latest.pt")
                latest = torch.load(
                    io.BytesIO(latest_payload), map_location="cpu", weights_only=True
                )
                history = json.loads(archive.read(f"{name}/history.json"))
                signature = checkpoint.get("signature", {})
                expected_signature = {
                    "manifest": data.manifest_hash,
                    "full": True,
                    "batch": 256,
                    "fanout": 5,
                    "hidden": 64,
                    "seed": 42,
                    "lr": 0.001,
                    "gen_lr": 0.001,
                    "budget": 0.2,
                    "adv_weight": 1.0,
                }
                if any(
                    signature.get(key) != value
                    for key, value in expected_signature.items()
                ):
                    raise ValueError(
                        f"{name} checkpoint configuration or preprocessing changed"
                    )
                if name == "E4" and any(
                    signature.get(key) != value
                    for key, value in {
                        "loss": "focal",
                        "alpha": 0.75,
                        "gamma": 2.0,
                        "patience": 5,
                    }.items()
                ):
                    raise ValueError("E4 focal configuration changed")
                epoch = checkpoint.get("epoch")
                if (
                    checkpoint.get("name") != name
                    or not isinstance(epoch, int)
                    or epoch < 1
                    or len(history) < epoch
                    or checkpoint.get("history") != history[:epoch]
                    or any(row.get("epoch") != i + 1 for i, row in enumerate(history))
                    or checkpoint.get("best_ap") != history[epoch - 1].get("ap")
                    or checkpoint["best_ap"] != max(row["ap"] for row in history)
                ):
                    raise ValueError(
                        f"{name} best checkpoint and training history disagree"
                    )
                if (
                    latest.get("name") != name
                    or latest.get("signature") != signature
                    or latest.get("epoch") != history[-1]["epoch"]
                    or latest.get("history") != history
                    or latest.get("best_ap") != checkpoint["best_ap"]
                    or set(latest.get("model", {})) != set(checkpoint["model"])
                ):
                    raise ValueError(f"{name} latest checkpoint and history disagree")
                if name == "E1":
                    baseline_hash = sha256(payload)
                    if checkpoint.get("gen") is not None:
                        raise ValueError("E1 unexpectedly contains generator weights")
                elif (
                    checkpoint.get("baseline_hash") != baseline_hash
                    or checkpoint.get("gen") is None
                ):
                    raise ValueError(f"{name} E1 initialization provenance is invalid")
                model = StandaloneHGNN(
                    [data.manifest["entity_counts"][kind] for kind in ENTITIES]
                )
                model.load_state_dict(checkpoint["model"], strict=True)
                model.eval()
                if name != "E1":
                    generator = StandaloneGenerator()
                    generator.load_state_dict(checkpoint["gen"], strict=True)
                checkpoints[name] = model
                provenance[name] = {
                    "archive": archive_name,
                    "archive_sha256": file_sha256(archive_path),
                    "checkpoint_sha256": sha256(payload),
                    "latest_checkpoint_sha256": sha256(latest_payload),
                    "history_sha256": sha256(archive.read(f"{name}/history.json")),
                    "best_epoch": epoch,
                    "recorded_best_ap": checkpoint["best_ap"],
                    "recorded_best_metrics": {
                        key: history[epoch - 1][key]
                        for key in ("ap", "roc_auc", "precision", "recall", "f1")
                    },
                    "signature": signature,
                    "baseline_hash": checkpoint.get("baseline_hash"),
                }
    return checkpoints, provenance


def _check_alignment(
    root: Path, data: StandaloneData
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if (data.train_rows, data.validation_rows) != EXPECTED_ROWS:
        raise ValueError("Unexpected chronological training/validation row counts")
    for split, start, labels in (
        ("train", 0, data.train_labels),
        ("validation", data.train_rows, data.validation_labels),
    ):
        frame = pl.read_parquet(
            root / f"data/splits/{split}.parquet",
            columns=["TransactionID", "TransactionDT", "isFraud"],
        )
        stop = start + len(labels)
        if (
            frame.height != len(labels)
            or not np.array_equal(
                frame["TransactionID"].to_numpy(), data.transaction_ids[start:stop]
            )
            or not np.array_equal(
                frame["TransactionDT"].to_numpy(), data.offsets[start:stop]
            )
            or not np.array_equal(frame["isFraud"].to_numpy(), labels)
        ):
            raise ValueError(f"Standalone rows do not match frozen {split} split")
    for path, expected in (
        (
            root / "artifacts/feature_engineering/model_features/hgnn_expanded.parquet",
            data.features[: data.train_rows],
        ),
        (
            root / "artifacts/hgnn/validation/expanded.parquet",
            data.features[data.train_rows :],
        ),
    ):
        frame = pl.read_parquet(path)
        if frame.columns != list(FEATURES) or not np.array_equal(
            frame.to_numpy().astype(np.float32), expected
        ):
            raise ValueError(f"Standalone feature ordering or values differ: {path}")
    return (
        data.transaction_ids[data.train_rows :],
        data.offsets[data.train_rows :],
        data.validation_labels,
    )


def _xgboost_scores(root: Path, limit: int) -> tuple[np.ndarray, np.ndarray, dict]:
    manifest = verify_benchmark_manifest(root)
    plan, spec, _ = benchmark_configuration(root)
    frame = pl.read_parquet(
        root / "artifacts/xgboost/benchmark/validation_features.parquet"
    )
    schema = json.loads(
        (root / "artifacts/xgboost/benchmark/validation_schema.json").read_text()
    )
    if (
        frame.columns != ["TransactionID", *spec.candidates]
        or schema.get("artifact_sha256")
        != file_sha256(root / "artifacts/xgboost/benchmark/validation_features.parquet")
        or schema.get("feature_names") != list(spec.candidates)
    ):
        raise ValueError("XGBoost frozen validation schema or checksum changed")
    subset = frame.head(limit)
    features = AssembledFeatures(
        subset["TransactionID"],
        subset.select(spec.candidates),
        tuple(schema["feature_types"]),
        pl.DataFrame(),
    )
    model = load_model(root / "artifacts/xgboost/benchmark/model.json", spec, plan)
    matrix = make_dmatrix(features, spec, plan)
    kwargs = (
        {"iteration_range": (0, int(model.best_iteration) + 1)}
        if model.attr("best_iteration")
        else {}
    )
    probabilities = model.predict(matrix, validate_features=True, **kwargs)
    margins = model.predict(
        matrix, output_margin=True, validate_features=True, **kwargs
    )
    if not np.allclose(probabilities, 1 / (1 + np.exp(-margins)), atol=1e-6):
        raise ValueError("XGBoost raw margins and probabilities disagree")
    return margins, probabilities, manifest


@torch.inference_mode()
def _graph_scores(
    model: StandaloneHGNN, data: StandaloneData, limit: int
) -> tuple[np.ndarray, np.ndarray, float]:
    """Replay validation in offset order with the notebook's seeded RNG stream."""
    rng = np.random.default_rng(42 + 999)
    indices = np.arange(data.train_rows, data.train_rows + limit)
    logits = []
    started = time.perf_counter()
    for start in range(0, limit, 256):
        batch = make_batch(data, indices[start : start + 256], rng, fanout=5)
        logits.append(model(batch).numpy())
    elapsed = time.perf_counter() - started
    scores = np.concatenate(logits)
    return scores, 1 / (1 + np.exp(-scores)), elapsed


def _log_mlflow(output: Path, evidence: dict, metrics: dict, full: bool) -> dict:
    db = output / "mlflow.db"
    mlflow.set_tracking_uri(f"sqlite:///{db.resolve()}")
    mlflow.set_experiment("phase9a_local_inference")
    runs = {}
    for name in MODELS:
        with mlflow.start_run(
            run_name=f"{name}_{'full' if full else 'bounded'}"
        ) as run:
            mlflow.set_tags(
                {
                    "model": name,
                    "split": "chronological_validation",
                    "scope": "full" if full else "bounded_prefix",
                    "source_provenance": "archive/checkpoint only",
                    "reproduction_status": evidence.get(
                        "metric_reproduction_status", "full_replay_pending"
                    ),
                }
            )
            mlflow.log_params({"rows": evidence["rows"], "feature_variant": "expanded"})
            hashes = evidence["provenance"].get(name, {})
            mlflow.log_dict(hashes, "source_provenance.json")
            mlflow.log_dict(metrics[name], "evaluation_metrics.json")
            mlflow.log_metrics(
                {
                    key: float(value)
                    for key, value in metrics[name].items()
                    if isinstance(value, (int, float))
                }
            )
            mlflow.log_artifact(
                str(output / f"{name.lower()}_validation.parquet"),
                artifact_path="predictions",
            )
            runs[name] = run.info.run_id
    return runs


def run(
    root: Path, *, limit: int, output: Path, artifact_dir: Path, log_mlflow: bool = True
) -> dict:
    """Score an ordered validation prefix; full scoring needs an explicit CLI flag."""
    started = time.perf_counter()
    torch.set_num_threads(1)
    data = load_data(artifact_dir / "fraud_preprocessed.zip")
    ids, offsets, labels = _check_alignment(root, data)
    if not 1 <= limit <= data.validation_rows:
        raise ValueError("Inference limit is outside chronological validation rows")
    models, provenance = load_checkpoints(artifact_dir, data)
    xgb_margins, xgb_probabilities, xgb_manifest = _xgboost_scores(root, limit)
    if not np.array_equal(
        pl.read_parquet(
            root / "artifacts/xgboost/benchmark/validation_features.parquet",
            columns=["TransactionID"],
        )["TransactionID"]
        .head(limit)
        .to_numpy(),
        ids[:limit],
    ):
        raise ValueError("XGBoost and graph validation IDs differ")
    scores = {"XGBoost": (xgb_margins, xgb_probabilities)}
    runtimes = {}
    for name in ("E1", "E3", "E4"):
        raw, probability, elapsed = _graph_scores(models[name], data, limit)
        scores[name] = (raw, probability)
        runtimes[name] = elapsed
    output.mkdir(parents=True, exist_ok=True)
    metrics = {}
    for name, (raw, probability) in scores.items():
        if (
            len(raw) != limit
            or not np.isfinite(raw).all()
            or not np.isfinite(probability).all()
        ):
            raise ValueError(f"{name} inference produced invalid scores")
        pl.DataFrame(
            {
                "TransactionID": ids[:limit],
                "TransactionDT": offsets[:limit],
                "isFraud": labels[:limit],
                "raw_score": raw,
                "fraud_probability": probability,
            }
        ).write_parquet(output / f"{name.lower()}_validation.parquet")
        metrics[name] = (
            evaluate_binary(labels[:limit], probability)
            if len(np.unique(labels[:limit])) == 2
            else {"rows": limit, "note": "one class; metrics unavailable"}
        )
    evidence = {
        "rows": limit,
        "full_validation": limit == data.validation_rows,
        "preprocessing_archive_sha256": file_sha256(
            artifact_dir / "fraud_preprocessed.zip"
        ),
        "preprocessing_manifest_sha256": data.manifest_hash,
        "provenance": {**provenance, "XGBoost": xgb_manifest},
        "graph_inference_seconds": runtimes,
        "total_runtime_seconds": time.perf_counter() - started,
    }
    if limit == data.validation_rows:
        benchmark = json.loads(
            (root / "artifacts/xgboost/benchmark/metrics.json").read_text()
        )["validation"]
        recorded = {
            "XGBoost": {
                "average_precision": benchmark["average_precision"],
                "roc_auc": benchmark["roc_auc"],
            },
            **{
                name: {
                    "average_precision": provenance[name]["recorded_best_metrics"][
                        "ap"
                    ],
                    "roc_auc": provenance[name]["recorded_best_metrics"]["roc_auc"],
                }
                for name in ("E1", "E3", "E4")
            },
        }
        evidence["metric_comparison"] = {
            name: {
                metric: {
                    "recorded": expected,
                    "reproduced": metrics[name][metric],
                    "absolute_difference": abs(metrics[name][metric] - expected),
                }
                for metric, expected in values.items()
            }
            for name, values in recorded.items()
        }
        evidence["metric_reproduction_status"] = (
            "within_1e-6"
            if all(
                item["absolute_difference"] <= 1e-6
                for comparison in evidence["metric_comparison"].values()
                for item in comparison.values()
            )
            else "investigate_difference"
        )
    if log_mlflow:
        evidence["local_mlflow_runs"] = _log_mlflow(
            output, evidence, metrics, limit == data.validation_rows
        )
    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n"
    )
    (output / "evidence.json").write_text(
        json.dumps(evidence, indent=2, sort_keys=True) + "\n"
    )
    return evidence


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 9A local validation inference")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--artifacts", type=Path, default=Path("artifacts/kaggle_training")
    )
    parser.add_argument("--output", type=Path, default=Path("models/phase9a/inference"))
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--limit", type=int, help="Bounded chronological prefix")
    choice.add_argument(
        "--full-validation", action="store_true", help="Score all 88,581 rows"
    )
    args = parser.parse_args()
    root = args.root.resolve()
    artifacts = (
        args.artifacts if args.artifacts.is_absolute() else root / args.artifacts
    )
    output = args.output if args.output.is_absolute() else root / args.output
    result = run(
        root,
        limit=EXPECTED_ROWS[1] if args.full_validation else args.limit,
        output=output,
        artifact_dir=artifacts,
    )
    print(
        json.dumps(
            {
                "rows": result["rows"],
                "output": str(output),
                "graph_inference_seconds": result["graph_inference_seconds"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
