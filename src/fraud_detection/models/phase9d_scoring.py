"""Frozen E4 held-out feature replay, temporal scoring and guarded evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import time
import zipfile
from pathlib import Path

import numpy as np
import polars as pl
import torch

from fraud_detection.models.phase9a_inference import load_checkpoints
from fraud_detection.models.phase9a_standalone import (
    FEATURES,
    StandaloneData,
    load_data,
    make_batch,
)
from fraud_detection.models.phase9bc_heldout import evaluate_heldout
from fraud_detection.models.phase9bc_metrics import apply_calibrator
from fraud_detection.models.phase9d_features import (
    _heldout_features,
    _read_history,
    _typed_entities,
    extend_temporal_index,
)
from fraud_detection.splitting.pipeline import sha256

SOURCE_COLUMNS = (
    "TransactionID",
    "TransactionDT",
    "TransactionAmt",
    "ProductCD",
    "C1",
    "D1",
    "V13",
    "DeviceType",
    "identity_available",
)
# Selected before held-out access in Phase 9B/C; changing it is a new evaluation.
FROZEN_E4_SHA256 = "8d73f4379189c08d8847efb6209d71a8b1a1b2c38b7f25d08b85389ca8615140"


def _frozen_config(path: Path, expected_hash: str) -> dict:
    """Reject any change to the candidate selected before held-out access."""
    actual = sha256(path)
    if (
        actual != expected_hash
        or path.with_suffix(".sha256").read_text().strip() != actual
    ):
        raise ValueError("Frozen E4 configuration checksum changed")
    config = json.loads(path.read_text())
    inference = config.get("inference", {})
    if (
        config.get("model") != "E4"
        or config.get("status") != "intended_candidate_not_promoted"
        or config.get("feature_contract", {}).get("names") != list(FEATURES)
        or inference.get("architecture") != "standalone_v1_clean_discriminator"
        or inference.get("time_rule") != "strictly_earlier_raw_offset"
        or inference.get("seed_components") != "disconnected"
        or config.get("calibrator", {}).get("method") != "platt"
        or not 0 < config.get("threshold", 0) < 1
    ):
        raise ValueError("Frozen E4 architecture or selection contract changed")
    return config


@torch.inference_mode()
def _score(
    model: torch.nn.Module, data: StandaloneData, config: dict
) -> tuple[np.ndarray, float]:
    """Run the frozen clean discriminator over independent strict-prior seed views."""
    inference = config["inference"]
    rng = np.random.default_rng(inference["rng_seed"])
    start = data.train_rows + data.validation_rows
    end = len(data.offsets)
    logits = []
    started = time.perf_counter()
    for first in range(start, end, inference["batch_size"]):
        seeds = np.arange(first, min(first + inference["batch_size"], end))
        batch = make_batch(data, seeds, rng, fanout=inference["fanout"])
        logits.append(model(batch).numpy())
    return np.concatenate(logits), time.perf_counter() - started


def run(root: Path, config_path: Path, config_hash: str, output: Path) -> dict:
    """Score held-out features, then attach labels and invoke the frozen evaluator."""
    if config_hash != FROZEN_E4_SHA256:
        raise ValueError("Phase 9D requires the preselected E4 configuration hash")
    started = time.perf_counter()
    torch.set_num_threads(1)
    config = _frozen_config(config_path, config_hash)
    artifact_dir = root / "artifacts/kaggle_training"
    preprocessing_path = artifact_dir / "fraud_preprocessed.zip"
    if (
        sha256(preprocessing_path)
        != config["feature_contract"]["preprocessing_archive_sha256"]
    ):
        raise ValueError("Frozen preprocessing archive checksum changed")
    data = load_data(preprocessing_path)
    if (
        data.manifest_hash
        != config["feature_contract"]["preprocessing_manifest_sha256"]
    ):
        raise ValueError("Frozen preprocessing manifest checksum changed")
    with zipfile.ZipFile(preprocessing_path) as archive:
        vocab_bytes = archive.read("vocabularies.json")
    if (
        hashlib.sha256(vocab_bytes).hexdigest()
        != config["feature_contract"]["vocabularies_sha256"]
    ):
        raise ValueError("Frozen entity vocabulary checksum changed")
    if (
        data.manifest["entity_counts"] != config["feature_contract"]["entity_counts"]
        or data.manifest["entities"] != config["feature_contract"]["entity_columns"]
    ):
        raise ValueError("Frozen typed entity contract changed")
    archive = artifact_dir / config["model_reference"]["archive"]
    if sha256(archive) != config["model_reference"]["archive_sha256"]:
        raise ValueError("Frozen E4 archive checksum changed")
    models, provenance = load_checkpoints(artifact_dir, data)
    if (
        provenance["E4"]["checkpoint_sha256"]
        != config["model_reference"]["checkpoint_sha256"]
    ):
        raise ValueError("Frozen E4 best checkpoint checksum changed")
    validation_predictions = (
        root / "models/phase9a/full_validation/e4_validation.parquet"
    )
    if (
        sha256(validation_predictions)
        != config["selection_provenance"]["e4_validation_prediction_sha256"]
    ):
        raise ValueError("Frozen selection prediction lineage changed")
    split = root / "data/splits/test.parquet"
    columns = list(
        dict.fromkeys((*SOURCE_COLUMNS, *data.manifest["entities"].values()))
    )
    frame = pl.read_parquet(split, columns=columns)
    ids = frame["TransactionID"].to_numpy()
    offsets = frame["TransactionDT"].to_numpy()
    if (
        frame.height != 88581
        or len(np.unique(ids)) != frame.height
        or np.any(offsets[1:] < offsets[:-1])
        or offsets[0] <= config["inference"]["validation_max_offset"]
    ):
        raise ValueError("Held-out split size, alignment or chronology changed")
    history_card1 = _read_history(root, data)
    features, replay_checks = _heldout_features(frame, data, history_card1)
    entity_ids, entity_diagnostics = _typed_entities(
        frame, data, json.loads(vocab_bytes)
    )
    extended = extend_temporal_index(data, features, ids, offsets, entity_ids)
    raw_scores, scoring_seconds = _score(models["E4"], extended, config)
    raw_probability = 1 / (1 + np.exp(-np.clip(raw_scores, -80, 80)))
    calibrated = apply_calibrator(config["calibrator"], raw_scores, raw_probability)
    # Fraud labels are read only after the complete graph scoring pass.
    alignment = pl.read_parquet(
        split, columns=["TransactionID", "TransactionDT", "isFraud"]
    )
    if not np.array_equal(
        alignment["TransactionID"].to_numpy(), ids
    ) or not np.array_equal(alignment["TransactionDT"].to_numpy(), offsets):
        raise ValueError("Held-out labels are not aligned with scored transactions")
    output.mkdir(parents=True, exist_ok=True)
    predictions_path = output / "e4_heldout_predictions.parquet"
    pl.DataFrame(
        {
            "TransactionID": ids,
            "TransactionDT": offsets,
            "isFraud": alignment["isFraud"],
            "raw_score": raw_scores,
            "fraud_probability": raw_probability,
        }
    ).write_parquet(predictions_path)
    pl.DataFrame(
        {
            "TransactionID": ids,
            "TransactionDT": offsets,
            "calibrated_probability": calibrated,
            "fraud_prediction": calibrated >= config["threshold"],
        }
    ).write_parquet(output / "e4_heldout_calibrated.parquet")
    provenance_path = output / "e4_heldout_provenance.json"
    record = {
        "model": "E4",
        "frozen_config_sha256": config_hash,
        "checkpoint_sha256": provenance["E4"]["checkpoint_sha256"],
        "preprocessing_manifest_sha256": data.manifest_hash,
        "preprocessing_archive_sha256": sha256(preprocessing_path),
        "vocabularies_sha256": hashlib.sha256(vocab_bytes).hexdigest(),
        "time_rule": config["inference"]["time_rule"],
        "prediction_sha256": sha256(predictions_path),
        "heldout_split_sha256": sha256(split),
        "historical_observations": len(data.offsets),
        "validation_history_included": True,
        "history_labels_used": False,
        "feature_order": list(FEATURES),
        "heldout_rows": len(ids),
        "replay_checks": replay_checks,
        "entity_lookup": entity_diagnostics,
        "scoring_seconds": scoring_seconds,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (1024 * 1024),
    }
    provenance_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    evaluation = evaluate_heldout(
        config_path,
        config_hash,
        predictions_path,
        provenance_path,
        split,
        output / "evaluation",
        root / "models/phase9a/full_validation/mlflow.db",
    )
    record["total_runtime_seconds"] = time.perf_counter() - started
    (output / "run.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n"
    )
    return evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description="Frozen E4 internal held-out scoring")
    parser.add_argument("--execute-held-out", action="store_true", required=True)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("models/phase9bc/evaluation/e4_frozen_inference.json"),
    )
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--output", type=Path, default=Path("models/phase9d/heldout"))
    args = parser.parse_args()
    root = args.root.resolve()

    def resolve(path: Path) -> Path:
        return path if path.is_absolute() else root / path

    result = run(root, resolve(args.config), args.config_sha256, resolve(args.output))
    print(
        json.dumps(
            {
                "rows": result["metrics"]["rows"],
                "metrics": result["metrics"],
                "output": str(resolve(args.output)),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
