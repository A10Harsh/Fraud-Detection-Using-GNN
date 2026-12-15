"""Create reproducible chronological splits from labelled merged transactions."""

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
from fraud_detection.logging import configure_logging
from fraud_detection.splitting.boundaries import choose_boundaries, validate_proportions
from fraud_detection.splitting.validation import (
    SPLITS,
    split_metadata,
    summarize,
    validate_integrity,
    validate_schema,
)

LOGGER = logging.getLogger("fraud_detection.splitting")


def load_params(path: Path) -> dict[str, Any]:
    """Read and validate only the temporal split configuration."""
    try:
        settings = yaml.safe_load(path.read_text(encoding="utf-8"))["temporal_split"]
        for key in ("source", "output_dir", "compression", "compression_level"):
            if key not in settings:
                raise KeyError(key)
        values = [float(settings[f"{name}_proportion"]) for name in SPLITS]
        validate_proportions(values)
        if (
            settings["compression"] != "zstd"
            or not 1 <= int(settings["compression_level"]) <= 22
        ):
            raise ValueError("compression must be zstd with level 1..22")
        return settings
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        raise DataValidationError(f"Invalid split parameters in {path}: {exc}") from exc


def sha256(path: Path) -> str:
    """Hash an artifact without loading it into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_plans(
    source: pl.LazyFrame, train_end: int, validation_end: int
) -> dict[str, pl.LazyFrame]:
    """Filter complete timestamp groups and deterministically sort each period."""
    timestamp = pl.col("TransactionDT")
    filters = {
        "train": timestamp <= train_end,
        "validation": (timestamp > train_end) & (timestamp <= validation_end),
        "test": timestamp > validation_end,
    }
    return {
        name: source.filter(condition).sort(["TransactionDT", "TransactionID"])
        for name, condition in filters.items()
    }


def run(params_path: Path) -> dict[str, Any]:
    """Validate source and cuts, sink Parquet files, then verify every split."""
    started = time.perf_counter()
    settings = load_params(params_path)
    source_path = Path(settings["source"])
    if not source_path.is_file():
        raise DataValidationError(f"Missing labelled merged Parquet: {source_path}")
    source = pl.scan_parquet(source_path)
    source_schema = validate_schema(source)
    source_summary = summarize(source)
    proportions = [float(settings[f"{name}_proportion"]) for name in SPLITS]
    train_end, validation_end, train_count, validation_cumulative = choose_boundaries(
        source, proportions
    )
    plans = build_plans(source, train_end, validation_end)
    output_dir = Path(settings["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    pending: list[tuple[Path, Path]] = []
    summaries: dict[str, dict[str, int]] = {}
    frames: dict[str, pl.LazyFrame] = {}
    try:
        for name in SPLITS:
            output = output_dir / f"{name}.parquet"
            temporary = output.with_suffix(".parquet.tmp")
            pending.append((temporary, output))
            plans[name].sink_parquet(
                temporary,
                compression=settings["compression"],
                compression_level=int(settings["compression_level"]),
                engine="streaming",
            )
            frames[name] = pl.scan_parquet(temporary)
            summaries[name] = summarize(frames[name])
            LOGGER.info("wrote %s split with %s rows", name, summaries[name]["rows"])
        validate_integrity(source_summary, summaries, frames, source_schema)
        metrics: dict[str, Any] = {
            "source": {
                "path": str(source_path),
                "bytes": source_path.stat().st_size,
                "sha256": sha256(source_path),
                "rows": source_summary["rows"],
                "fraud_count": source_summary["fraud"],
            },
            "requested_proportions": dict(zip(SPLITS, proportions, strict=True)),
            "boundary_method": (
                "nearest cumulative timestamp group; earlier tie; labels excluded"
            ),
            "train_end_transaction_dt": train_end,
            "validation_end_transaction_dt": validation_end,
            "selected_cumulative_rows": {
                "train": train_count,
                "validation": validation_cumulative,
            },
            "splits": {},
        }
        for name, (temporary, _) in zip(SPLITS, pending, strict=True):
            metrics["splits"][name] = {
                **split_metadata(summaries[name], source_summary["rows"]),
                "artifact_bytes": temporary.stat().st_size,
                "sha256": sha256(temporary),
            }
        metrics["total_artifact_bytes"] = sum(
            metrics["splits"][name]["artifact_bytes"] for name in SPLITS
        )
        metrics["execution_seconds"] = round(time.perf_counter() - started, 3)
        metrics["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        for temporary, output in pending:
            os.replace(temporary, output)
        metrics_path = output_dir / "split_metrics.json"
        temporary_metrics = metrics_path.with_suffix(".json.tmp")
        temporary_metrics.write_text(
            json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(temporary_metrics, metrics_path)
        LOGGER.info(
            "temporal split complete: %s",
            {
                "execution_seconds": metrics["execution_seconds"],
                "total_artifact_bytes": metrics["total_artifact_bytes"],
            },
        )
        return metrics
    finally:
        for temporary, _ in pending:
            temporary.unlink(missing_ok=True)


def main() -> None:
    """CLI entry point for the DVC temporal split stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    args = parser.parse_args()
    configure_logging()
    try:
        run(args.params)
    except (DataValidationError, pl.exceptions.PolarsError, OSError) as exc:
        LOGGER.error("temporal splitting failed: %s", exc)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
