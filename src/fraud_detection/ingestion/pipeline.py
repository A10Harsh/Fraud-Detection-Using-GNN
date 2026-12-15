"""Validate and merge IEEE-CIS raw data into versioned Parquet artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import resource
import time
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from fraud_detection.errors import DataValidationError
from fraud_detection.ingestion.schema import scan_csv
from fraud_detection.ingestion.validation import profile, validate_identity_keys
from fraud_detection.logging import configure_logging

LOGGER = logging.getLogger("fraud_detection.ingestion")


def load_params(path: Path) -> dict[str, Any]:
    """Load and validate Phase 2 settings relative to the working directory."""
    try:
        params = yaml.safe_load(path.read_text(encoding="utf-8"))["ingestion"]
        if (
            params["compression"] != "zstd"
            or not 1 <= int(params["compression_level"]) <= 22
        ):
            raise ValueError("compression must be zstd with level 1..22")
        for key in (
            "raw_dir",
            "interim_dir",
            "expected_train_rows",
            "expected_test_rows",
        ):
            if key not in params:
                raise KeyError(key)
        return params
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        raise DataValidationError(
            f"Invalid ingestion parameters in {path}: {exc}"
        ) from exc


def sha256(path: Path) -> str:
    """Hash a raw file in bounded chunks for source lineage."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ingest_split(
    raw_dir: Path, split: str, expected_rows: int
) -> tuple[pl.LazyFrame, dict[str, Any]]:
    """Validate a raw pair, then build its cardinality-preserving left join."""
    transaction = scan_csv(raw_dir / f"{split}_transaction.csv", "transaction", split)
    identity = scan_csv(raw_dir / f"{split}_identity.csv", "identity", split)
    transaction_profile = profile(transaction, kind="transaction", split=split)
    identity_profile = profile(identity, kind="identity", split=split)
    if transaction_profile["rows"] != expected_rows:
        raise DataValidationError(
            f"{split} transaction rows {transaction_profile['rows']} "
            f"differ from expected {expected_rows}"
        )
    validate_identity_keys(transaction, identity, split)
    if split == "test":
        identity = identity.rename({f"id-{i:02d}": f"id_{i:02d}" for i in range(1, 39)})
    identity = identity.with_columns(pl.lit(True).alias("identity_available"))
    merged = transaction.join(
        identity, on="TransactionID", how="left", maintain_order="left"
    ).with_columns(pl.col("identity_available").fill_null(False))
    return merged, {
        "transaction": transaction_profile,
        "identity": identity_profile,
        "orphan_identity_rows": 0,
    }


def run(params_path: Path) -> dict[str, Any]:
    """Execute validation first, then atomically publish both Parquet outputs."""
    started = time.perf_counter()
    settings = load_params(params_path)
    raw_dir, interim_dir = Path(settings["raw_dir"]), Path(settings["interim_dir"])
    interim_dir.mkdir(parents=True, exist_ok=True)
    plans: dict[str, pl.LazyFrame] = {}
    profiles: dict[str, Any] = {}
    for split in ("train", "test"):
        plans[split], profiles[split] = ingest_split(
            raw_dir, split, int(settings[f"expected_{split}_rows"])
        )
        LOGGER.info("validated %s inputs", split)
    submission = scan_csv(raw_dir / "sample_submission.csv", "submission", "test")
    submission_profile = profile(submission, kind="submission", split="test")
    if submission_profile["rows"] != profiles["test"]["transaction"]["rows"]:
        raise DataValidationError("Submission row count differs from test data")
    missing_submission_ids = (
        submission.select("TransactionID")
        .join(
            scan_csv(raw_dir / "test_transaction.csv", "transaction", "test").select(
                "TransactionID"
            ),
            on="TransactionID",
            how="anti",
        )
        .select(pl.len())
        .collect(engine="streaming")
        .item()
    )
    if missing_submission_ids:
        raise DataValidationError("Submission contains unknown TransactionID values")
    profiles["submission"] = submission_profile
    pending: list[tuple[Path, Path]] = []
    try:
        for split in ("train", "test"):
            output = interim_dir / f"{split}_merged.parquet"
            temporary = output.with_suffix(".parquet.tmp")
            pending.append((temporary, output))
            plans[split].sink_parquet(
                temporary,
                compression="zstd",
                compression_level=int(settings["compression_level"]),
                engine="streaming",
            )
            merged = pl.scan_parquet(temporary)
            summary = (
                merged.select(
                    pl.len().alias("rows"),
                    pl.col("TransactionID").n_unique().alias("unique_ids"),
                    pl.col("identity_available").sum().alias("identity_available_rows"),
                )
                .collect(engine="streaming")
                .row(0, named=True)
            )
            expected = profiles[split]["transaction"]["rows"]
            if summary["rows"] != expected or summary["unique_ids"] != expected:
                raise DataValidationError(
                    f"{split} post-merge row count or ID uniqueness failed: {summary}"
                )
            if (
                summary["identity_available_rows"]
                != profiles[split]["identity"]["rows"]
            ):
                raise DataValidationError(
                    f"{split} identity availability does not match identity row count"
                )
            profiles[split]["merged"] = {
                "rows": int(summary["rows"]),
                "columns": len(merged.collect_schema()),
                "identity_available_rows": int(summary["identity_available_rows"]),
                "artifact_bytes": temporary.stat().st_size,
            }
        raw_files = sorted(raw_dir.glob("*.csv"))
        sources = {
            path.name: {"bytes": path.stat().st_size, "sha256": sha256(path)}
            for path in raw_files
        }
        metrics = {
            "splits": profiles,
            "sources": sources,
            "raw_bytes": sum(item["bytes"] for item in sources.values()),
            "parquet_bytes": sum(
                profiles[split]["merged"]["artifact_bytes"] for split in plans
            ),
            "duration_seconds": round(time.perf_counter() - started, 3),
            "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }
        for temporary, output in pending:
            os.replace(temporary, output)
        metrics_path = interim_dir / "ingestion_metrics.json"
        temporary_metrics = metrics_path.with_suffix(".json.tmp")
        temporary_metrics.write_text(
            json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(temporary_metrics, metrics_path)
        LOGGER.info(
            "ingestion complete: %s",
            {
                "raw_bytes": metrics["raw_bytes"],
                "parquet_bytes": metrics["parquet_bytes"],
                "duration_seconds": metrics["duration_seconds"],
            },
        )
        return metrics
    finally:
        for temporary, _ in pending:
            temporary.unlink(missing_ok=True)


def main() -> None:
    """CLI entry point used by the DVC ingestion stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    args = parser.parse_args()
    configure_logging()
    try:
        run(args.params)
    except (DataValidationError, pl.exceptions.PolarsError, OSError) as exc:
        LOGGER.error("ingestion failed: %s", exc)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
