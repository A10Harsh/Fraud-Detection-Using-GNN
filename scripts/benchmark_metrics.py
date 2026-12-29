"""Statistics and standalone charts for isolated E4 runtime benchmarks."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np

TEMPORAL = "late_tied_or_duplicate_transaction"


def decode_stats(line: str) -> dict | None:
    """Remove Docker screen-control prefixes before parsing the first service row."""
    cleaned = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", line)
    try:
        value = json.loads(cleaned)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        return None


def summary(values: list[float]) -> dict:
    """Describe observed samples without extrapolating tail percentiles."""
    if not values:
        return {"count": 0}
    result = {"count": len(values), "mean": float(np.mean(values))}
    result.update({f"p{p}": float(np.percentile(values, p)) for p in (50, 90, 95, 99)})
    return {**result, "min": min(values), "max": max(values)}


def aggregate(name: str, samples: list[dict], elapsed: float, **extra: object) -> dict:
    """Keep successful scoring, temporal rejections and failures distinct."""
    ok = [row for row in samples if row["status"] == 200]
    temporal = [
        row for row in samples if row["status"] == 409 and row.get("error") == TEMPORAL
    ]
    failures = [row for row in samples if row not in ok and row not in temporal]
    return {
        "name": name,
        **extra,
        "elapsed_seconds": elapsed,
        "requests": len(samples),
        "successes": len(ok),
        "transactions": sum(row["rows"] for row in ok),
        "expected_temporal_rejections": len(temporal),
        "infrastructure_or_other_failures": len(failures),
        "timeouts": sum(row["status"] == 0 for row in samples),
        "failure_rate": len(failures) / max(1, len(samples)),
        "timeout_rate": sum(row["status"] == 0 for row in samples)
        / max(1, len(samples)),
        "requests_per_second": len(ok) / elapsed,
        "transactions_per_second": sum(row["rows"] for row in ok) / elapsed,
        "latency_ms": summary([row["latency_ms"] for row in ok]),
        "all_attempt_latency_ms": summary([row["latency_ms"] for row in samples]),
        "scheduled_latency_ms": summary([row["scheduled_latency_ms"] for row in ok]),
        "samples": samples,
    }


def plots(report: dict, destination: Path) -> None:
    """Export latency/throughput figures; no restricted rows enter charts."""
    os.environ.setdefault("MPLCONFIGDIR", str(destination / ".matplotlib-cache"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sequential = report["sequential"]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    sizes = [row["batch_size"] for row in sequential]
    for percentile in (50, 95, 99):
        axes[0].plot(
            sizes,
            [row["latency_ms"][f"p{percentile}"] for row in sequential],
            marker="o",
            label=f"P{percentile}",
        )
    axes[0].axhline(100, color="grey", linestyle="--", label="Single-row target")
    axes[0].set(xlabel="Batch size", ylabel="HTTP latency (ms)")
    axes[0].legend()
    axes[1].plot(
        sizes,
        [row["transactions_per_second"] for row in sequential],
        marker="o",
    )
    axes[1].set(xlabel="Batch size", ylabel="Successful transactions / second")
    for axis in axes:
        axis.set_xscale("log", base=2)
        axis.set_xticks(sizes, labels=[str(size) for size in sizes])
    axes[1].set_title("HTTP phase; async graph delivery excluded", fontsize=10)
    figure.savefig(destination / "latency-throughput.png", dpi=160)
    plt.close(figure)
    figure, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    load = report["concurrent"]
    axes[0].plot(
        [row["clients"] for row in load],
        [row["latency_ms"].get("p95", float("nan")) for row in load],
        marker="o",
    )
    axes[0].set(xlabel="Concurrent HTTP clients", ylabel="Accepted-request P95 (ms)")
    axes[1].plot(
        [row["offered_rps"] for row in report["sustained"]],
        [
            row["scheduled_latency_ms"].get("p95", float("nan"))
            for row in report["sustained"]
        ],
        marker="o",
    )
    axes[1].axhline(100, color="grey", linestyle="--")
    axes[1].set(xlabel="Offered requests / second", ylabel="Scheduled-arrival P95 (ms)")
    axes[2].plot(
        [row["offered_rps"] for row in report["sustained"]],
        [row["graph_drain"]["drain_seconds"] for row in report["sustained"]],
        marker="o",
    )
    axes[2].axhline(5, color="grey", linestyle="--", label="Drain criterion")
    axes[2].set(
        xlabel="Offered requests / second", ylabel="Final Neo4j drain (seconds)"
    )
    axes[2].legend()
    figure.savefig(destination / "load-capacity.png", dpi=160)
    plt.close(figure)
    figure, axis = plt.subplots(figsize=(9, 4), layout="constrained")
    metrics = (
        "features_ms",
        "entities_ms",
        "graph_extract_ms",
        "forward_ms",
        "persistence_ms",
    )
    labels = (
        "Features",
        "Entity lookup",
        "Temporal graph",
        "Model forward",
        "ORM/payload/SQL persistence",
    )
    bottom = np.zeros(len(sizes))
    for metric, label in zip(metrics, labels, strict=True):
        values = [
            report["stage_ms_by_batch"][str(size)][metric]["mean"] for size in sizes
        ]
        axis.bar([str(size) for size in sizes], values, bottom=bottom, label=label)
        bottom += np.asarray(values)
    axis.set(xlabel="Batch size", ylabel="Mean component wall time (ms)")
    axis.legend(ncol=3, fontsize=8)
    figure.savefig(destination / "stage-breakdown.png", dpi=160)
    plt.close(figure)
