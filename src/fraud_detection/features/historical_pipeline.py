"""Train-only historical artifact generation and provenance checks."""

from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

import polars as pl

from fraud_detection.features.historical import (
    HistoricalFeatureError,
    _digest,
    load_historical_config,
    transform_historical,
)
from fraud_detection.features.inventory import training_source
from fraud_detection.splitting.pipeline import sha256


def run_training_historical(root: Path, output_dir: Path) -> dict[str, Any]:
    """Build and read back ignored train-only artifacts with hash provenance."""
    from fraud_detection.features.contracts import load_contract
    from fraud_detection.features.preprocessing import load_preprocessing_plan

    if output_dir != Path("artifacts/feature_engineering/historical"):
        raise HistoricalFeatureError(
            "Output must be artifacts/feature_engineering/historical"
        )
    started = time.perf_counter()
    definitions = load_contract(root / "configs/features/feature_contract.yaml")
    plan = load_preprocessing_plan(
        root / "configs/features/preprocessing.yaml", definitions
    )
    config = load_historical_config(
        root / "configs/features/historical.yaml", plan, definitions
    )
    source, manifest, train_hash = training_source(root)
    required = [
        "TransactionID",
        "TransactionDT",
        "TransactionAmt",
        *config.entity_columns,
        config.associated_column,
    ]
    frame = source.select(required).collect()
    features, state = transform_historical(frame, config)
    target = root / output_dir
    target.mkdir(parents=True, exist_ok=True)
    path = target / "historical_features.parquet"
    features.write_parquet(path)
    readback = pl.read_parquet(path)
    if readback.shape != features.shape or not readback.equals(features):
        raise HistoricalFeatureError("Historical artifact readback differs from output")
    if sha256(root / "data/splits/train.parquet") != train_hash:
        raise HistoricalFeatureError(
            "Training Parquet changed during historical computation"
        )
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_mb = peak_rss / (1024 * 1024 if sys.platform == "darwin" else 1024)
    report: dict[str, Any] = {
        "schema_version": 1,
        "status": "experimental_offline",
        "training_sha256": train_hash,
        "training_rows": manifest["splits"]["train"]["transaction_count"],
        "config_sha256": _digest(config),
        "artifact_sha256": sha256(path),
        "output_columns": features.columns,
        "rows": features.height,
        "last_raw_offset": state.pending_offset,
        "runtime_seconds": round(time.perf_counter() - started, 3),
        "peak_rss_mb": round(peak_rss_mb, 1),
        "summary": {
            name: {
                "non_null": features[name].count(),
                "min": features[name].min(),
                "median": features[name].median(),
                "max": features[name].max(),
            }
            for name in features.columns
            if name != "TransactionID"
        },
    }
    deterministic = {
        key: value
        for key, value in report.items()
        if key not in {"runtime_seconds", "peak_rss_mb"}
    }
    (target / "historical_metrics.json").write_text(
        json.dumps(deterministic, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


if __name__ == "__main__":
    from fraud_detection.eda.access import repository_root

    result = run_training_historical(
        repository_root(Path.cwd()),
        Path("artifacts/feature_engineering/historical"),
    )
    print(
        json.dumps(
            {
                key: result[key]
                for key in ("training_sha256", "runtime_seconds", "peak_rss_mb")
            },
            sort_keys=True,
        )
    )
