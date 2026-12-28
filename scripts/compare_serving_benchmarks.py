"""Compare paired isolated E4 benchmarks without changing their observations."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from benchmark_metrics import summary


def comparison(before: dict, after: dict) -> dict:
    """Match workload names, keep extra capacity probes and report sampling limits."""
    if before["bundle_sha256"] != after["bundle_sha256"]:
        raise ValueError("Cannot compare different frozen bundles")
    for key in ("warmup", "repetitions", "concurrent_requests", "duration"):
        if before["arguments"][key] != after["arguments"][key]:
            raise ValueError(f"Workload differs: {key}")
    if before["docker_capacity"] != after["docker_capacity"]:
        raise ValueError("Docker resource capacity differs")
    paired = {}
    for section in ("sequential", "concurrent", "sustained"):
        old = {row["name"]: row for row in before[section]}
        paired[section] = [
            {"name": row["name"], "before": old.get(row["name"]), "after": row}
            for row in after[section]
        ]
    return {
        "before_project": before["project"],
        "after_project": after["project"],
        "bundle_sha256": before["bundle_sha256"],
        "images": {"before": before["images"], "after": after["images"]},
        "startup": {"before": before["startup"], "after": after["startup"]},
        "paired": paired,
        "resources": {
            "before": before["resources"]["services"],
            "after": after["resources"]["services"],
        },
        "maximum_observed_sustainable_rps": {
            "before": before["maximum_observed_sustainable_rps"],
            "after": after["maximum_observed_sustainable_rps"],
        },
    }


def lock_and_lookup_time(directory: Path) -> dict:
    """Bound non-scoring service time; it includes lock wait, lookup and journal."""
    rows = [
        json.loads(line)
        for line in (directory / "server-timings.jsonl").read_text().splitlines()
    ]
    result = {}
    for clients in (1, 5, 10, 20, 50):
        prefix = f"bench-concurrent{clients}-"
        values = [
            max(
                0.0,
                row["service_ms"]
                - row.get("score_ms", 0)
                - row.get("persistence_ms", 0),
            )
            for row in rows
            if row["kind"] == "request"
            and row.get("status") == 200
            and row["key"].startswith(prefix)
        ]
        result[str(clients)] = summary(values)
    return result


def plot(before: dict, after: dict, destination: Path) -> None:
    """Export paired latency, persistence and graph-drain comparisons."""
    os.environ.setdefault("MPLCONFIGDIR", str(destination / ".matplotlib-cache"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    figure, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    for report, label in ((before, "Before"), (after, "After")):
        axes[0].plot(
            [r["batch_size"] for r in report["sequential"]],
            [r["latency_ms"]["p95"] for r in report["sequential"]],
            marker="o",
            label=label,
        )
        axes[1].plot(
            [r["offered_rps"] for r in report["sustained"] if r["offered_rps"] <= 3],
            [
                r["graph_drain"]["drain_seconds"]
                for r in report["sustained"]
                if r["offered_rps"] <= 3
            ],
            marker="o",
            label=label,
        )
    axes[0].set(xlabel="Batch size", ylabel="HTTP P95 (ms)", xscale="log")
    axes[1].set(xlabel="Offered requests / second", ylabel="Graph drain (seconds)")
    sizes = list(after["stage_ms_by_batch"])
    positions = np.arange(len(sizes))
    for shift, report, label in ((-0.18, before, "Before"), (0.18, after, "After")):
        axes[2].bar(
            positions + shift,
            [report["stage_ms_by_batch"][n]["persistence_ms"]["mean"] for n in sizes],
            width=0.36,
            label=label,
        )
    axes[2].set_xticks(positions, sizes)
    axes[2].set(xlabel="Batch size", ylabel="Mean persistence (ms)")
    for axis in axes:
        axis.legend()
    figure.savefig(destination / "before-after.png", dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline = json.loads(args.before.read_text())
    optimized = json.loads(args.after.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    result = comparison(baseline, optimized)
    result["lock_lookup_and_journal_ms"] = {
        "before": lock_and_lookup_time(args.before.parent),
        "after": lock_and_lookup_time(args.after.parent),
    }
    (args.output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    plot(baseline, optimized, args.output)
