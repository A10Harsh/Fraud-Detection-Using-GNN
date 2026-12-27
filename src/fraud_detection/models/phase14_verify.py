"""Deterministic validation-only parity check for the frozen E4 bundle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from fraud_detection.models.phase9a_standalone import make_batch, sha256
from fraud_detection.models.phase14_bundle import load_bundle
from fraud_detection.models.phase14_inference import E4InferenceEngine


def verify(
    bundle: Path, predictions: Path, output: Path, limit: int | None = None
) -> dict:
    """Compare seeded bounded replay with the original Phase 9A validation scores."""
    torch.set_num_threads(1)
    model, data, config, _, _ = load_bundle(bundle)
    limit = data.validation_rows if limit is None else limit
    if not 1 <= limit <= data.validation_rows:
        raise ValueError("Validation parity row limit is out of bounds")
    if (
        sha256(predictions.read_bytes())
        != config["selection_provenance"]["e4_validation_prediction_sha256"]
    ):
        raise ValueError("Frozen E4 validation prediction source changed")
    expected = pl.read_parquet(
        predictions, columns=["TransactionID", "raw_score"]
    ).head(limit)
    start = data.train_rows
    if not np.array_equal(
        expected["TransactionID"].to_numpy(),
        data.transaction_ids[start : start + limit],
    ):
        raise ValueError("Validation prediction alignment changed")
    rng = np.random.default_rng(config["inference"]["rng_seed"])
    recorded = expected["raw_score"].to_numpy()
    maximum = 0.0
    with torch.inference_mode():
        for first in range(0, limit, config["inference"]["batch_size"]):
            last = min(first + config["inference"]["batch_size"], limit)
            batch = make_batch(
                data,
                np.arange(start + first, start + last),
                rng,
                fanout=config["inference"]["fanout"],
            )
            actual = model(batch).numpy()
            maximum = max(maximum, float(np.max(np.abs(actual - recorded[first:last]))))
    if maximum > 1e-5:
        raise ValueError(f"Frozen E4 validation parity failed: {maximum}")

    def sample(identifier: int, offset: int) -> dict:
        row = {column: None for column in data.manifest["entities"].values()}
        row.update(
            {
                "TransactionID": identifier,
                "TransactionDT": offset,
                "TransactionAmt": 10.0,
                "identity_available": False,
                "ProductCD": "W",
                "C1": 1.0,
                "D1": None,
                "V13": None,
                "DeviceType": None,
            }
        )
        return row

    next_id = int(np.max(data.transaction_ids)) + 1
    next_time = int(data.offsets[-1]) + 1
    records = [sample(next_id, next_time), sample(next_id + 1, next_time + 1)]
    single = E4InferenceEngine(bundle)
    batched = E4InferenceEngine(bundle)
    single_scores = [single.score_one(row)["raw_score"] for row in records]
    batch_scores = [row["raw_score"] for row in batched.score_batch(records)]
    serving_difference = float(np.max(np.abs(np.subtract(single_scores, batch_scores))))
    if serving_difference > 1e-6:
        raise ValueError("Single/batch scoring parity failed")
    result = {
        "schema": "e4_inference_parity_v1",
        "rows": limit,
        "max_absolute_raw_score_difference": maximum,
        "tolerance": 1e-5,
        "single_batch_max_absolute_difference": serving_difference,
        "validation_prediction_sha256": sha256(predictions.read_bytes()),
        "bundle_sha256": sha256(bundle.read_bytes()),
        "status": "passed",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify frozen E4 bundle parity")
    parser.add_argument(
        "--bundle", type=Path, default=Path("artifacts/phase14/e4_inference_bundle.zip")
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=Path("models/phase9a/full_validation/e4_validation.parquet"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/phase14/verification.json")
    )
    args = parser.parse_args()
    print(verify(args.bundle, args.predictions, args.output))


if __name__ == "__main__":
    main()
