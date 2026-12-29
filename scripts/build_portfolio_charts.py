"""Regenerate privacy-safe portfolio figures from the tracked aggregate export."""

from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/assets/data/portfolio-metrics.json"
OUTPUT = ROOT / "docs/assets/charts"
NAVY, TEAL, INDIGO, AMBER, GRAY = (
    "#16324f",
    "#0f766e",
    "#6366f1",
    "#b45309",
    "#64748b",
)


def save(figure: plt.Figure, name: str, subtitle: str) -> None:
    """Save deterministic SVG/PNG assets with shared typography and captions."""
    figure.text(0.02, 0.025, subtitle, fontsize=9, color=GRAY)
    figure.tight_layout(rect=(0.01, 0.075, 0.99, 0.93), pad=1.5)
    for extension in ("svg", "png"):
        metadata = {"Date": None} if extension == "svg" else {"Software": "Matplotlib"}
        figure.savefig(
            OUTPUT / f"{name}.{extension}",
            dpi=180,
            facecolor="white",
            metadata=metadata,
        )
        if extension == "svg":
            # Matplotlib pads path lines; normalize only whitespace for clean diffs.
            path = OUTPUT / f"{name}.svg"
            path.write_text(
                "\n".join(line.rstrip() for line in path.read_text().splitlines())
                + "\n"
            )
    plt.close(figure)


def model_comparison(data: dict) -> None:
    """Compare the same final validation period at independently selected points."""
    rows = data["comparison"]
    colors = [NAVY, GRAY, INDIGO, TEAL]
    names = ["XGBoost", "E1 HGNN", "E3 AGAEP BCE", "E4 AGAEP Focal"]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    values = [row["average_precision"] for row in rows]
    bars = axes[0].barh(names[::-1], values[::-1], color=colors[::-1], height=0.62)
    axes[0].bar_label(bars, fmt="%.4f", padding=5)
    prevalence = (
        data["comparison_scope"]["fraud_count"] / data["comparison_scope"]["rows"]
    )
    axes[0].axvline(prevalence, color=GRAY, linestyle=":", label="Fraud prevalence")
    axes[0].set(
        xlim=(0, 0.35),
        xlabel="Average precision",
        title="XGBoost leads ranking performance",
    )
    axes[0].legend(loc="lower right", frameon=False, fontsize=9)
    offsets = [(6, 5), (6, -14), (6, 6), (6, 5)]
    for row, label, color, offset in zip(rows, names, colors, offsets, strict=True):
        axes[1].scatter(row["recall"] * 100, row["precision"] * 100, color=color, s=90)
        axes[1].annotate(
            label,
            (row["recall"] * 100, row["precision"] * 100),
            xytext=offset,
            textcoords="offset points",
            fontsize=9,
        )
    axes[1].set(
        xlim=(19, 30),
        ylim=(40, 50),
        xlabel="Recall (%)",
        ylabel="Precision (%)",
        title="E4 trades coverage for alert precision",
    )
    figure.suptitle(
        "Four-model chronological comparison", fontsize=17, color=NAVY, x=0.5
    )
    save(
        figure,
        "model-comparison",
        "Final validation: 29,527 rows / 981 frauds. Each model uses its earlier "
        "selected calibration and threshold. No production approval.",
    )


def heldout_limits(data: dict) -> None:
    """Expose both frozen operating-limit breaches without retuning the candidate."""
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for axis, key, title in zip(
        axes,
        ("false_positive_rate", "review_rate"),
        ("False-positive rate", "Review rate"),
        strict=True,
    ):
        measured = 100 * data["heldout"][key]
        limit = 100 * data["frozen_operating_limits"][key]
        bars = axis.barh(["Frozen E4"], [measured], color=AMBER, height=0.45)
        axis.bar_label(bars, labels=[f"{measured:.3f}%"], padding=7)
        axis.axvline(
            limit, color=NAVY, linestyle="--", label=f"Frozen limit: {limit:g}%"
        )
        axis.set(
            xlim=(0, max(measured, limit) * 1.4),
            ylim=(-0.8, 0.8),
            xlabel="Transactions (%)",
            title=title,
        )
        axis.legend(loc="upper right", frameon=False, fontsize=9)
    figure.suptitle("Held-out operating limits were breached", fontsize=17, color=NAVY)
    save(
        figure,
        "heldout-operating-limits",
        "88,581 held-out rows. Threshold 0.22193047404289246 remains unchanged. "
        "Limits are hypothetical operating constraints.",
    )


def serving_performance(data: dict) -> None:
    """Show batch gains alongside concurrency regressions and overload failure."""
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    for name, label, color, marker in (
        ("before", "Before", GRAY, "o"),
        ("after", "After", TEAL, "s"),
    ):
        run = data["performance"][name]
        axes[0].plot(
            range(7),
            [r["latency_ms"]["p95"] for r in run["sequential"]],
            marker=marker,
            color=color,
            label=label,
        )
        axes[1].plot(
            [r["clients"] for r in run["concurrent"]],
            [r["latency_ms"]["p95"] for r in run["concurrent"]],
            marker=marker,
            color=color,
            label=label,
        )
    axes[0].set(
        xticks=range(7),
        xticklabels=[1, 2, 8, 32, 64, 128, 256],
        xlabel="Tied rows per request",
        ylabel="HTTP P95 (ms)",
        title="Batch latency · 50 requests / size",
    )
    axes[0].legend(frameon=False)
    axes[1].set(
        xticks=[1, 5, 10, 20, 50],
        xlabel="Concurrent clients",
        ylabel="Accepted HTTP P95 (ms)",
        title="Concurrent latency regressed",
    )
    capacity = data["capacity"]
    axes[2].plot(
        [r["offered_rps"] for r in capacity],
        [r["scheduled_latency_ms"]["p95"] for r in capacity],
        marker="o",
        color=INDIGO,
    )
    axes[2].axhline(
        data["benchmark_method"]["target_p95_ms"],
        color=AMBER,
        linestyle="--",
        label="Provisional 100 ms target",
    )
    axes[2].set(
        yscale="log",
        xticks=[80, 120, 160, 200],
        xlabel="Offered requests/s · 30 s",
        ylabel="Scheduled-arrival P95 (ms)",
        title="200/s fails through queueing",
    )
    axes[2].legend(frameon=False, fontsize=8, loc="upper left")
    figure.suptitle(
        "Serving performance: gains, trade-offs and a local limit",
        fontsize=17,
        color=NAVY,
    )
    save(
        figure,
        "serving-performance",
        "M2 / Linux ARM64; internal HTTP; API 2 CPU / 2 GiB. Capacity is a separate "
        "run. Temporal 409 rejections are excluded from accepted latency.",
    )


def persistence_projection(data: dict) -> None:
    """Compare persistence spans and final graph drain from the matched runs."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    runs = [data["performance"][name] for name in ("before", "after")]
    values = [r["batch256_stage_mean_ms"]["persistence_ms"] for r in runs]
    bars = axes[0].bar(["Before", "After"], values, color=[GRAY, TEAL], width=0.5)
    axes[0].bar_label(bars, fmt="%.2f", padding=5)
    axes[0].set(
        ylim=(0, max(values) * 1.25),
        ylabel="Mean persistence span (ms)",
        title="Batch-256 persistence",
    )
    values = [r["drain_at_3rps_seconds"] for r in runs]
    bars = axes[1].bar(["Before", "After"], values, color=[GRAY, TEAL], width=0.5)
    axes[1].bar_label(bars, labels=[f"{v:.4f}" for v in values], padding=5)
    axes[1].set(
        yscale="log",
        ylim=(0.003, 100),
        ylabel="Final graph drain (seconds, log scale)",
        title="After the matched 3 requests/s window",
    )
    figure.suptitle(
        "Bulk SQL persistence and recoverable graph delivery", fontsize=17, color=NAVY
    )
    save(
        figure,
        "persistence-and-projection",
        "Persistence includes Python preparation and commit. Final graph drain is "
        "separate from HTTP response latency; no distributed atomic commit is claimed.",
    )


def resources(data: dict) -> None:
    """Report cgroup observations without attributing whole-run peaks to code alone."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    services = ["api", "postgres", "neo4j", "dashboard"]
    positions = np.arange(len(services))
    for i, (name, color) in enumerate((("before", GRAY), ("after", TEAL))):
        run = data["performance"][name]["resources"]
        axes[0].bar(
            positions + (i - 0.5) * 0.35,
            [run[s]["peak_memory_bytes"] / 1024**2 for s in services],
            width=0.35,
            color=color,
            label=name.title(),
        )
        axes[1].bar(
            positions + (i - 0.5) * 0.35,
            [run[s]["cpu_usage_seconds"] for s in services],
            width=0.35,
            color=color,
        )
    axes[0].set(
        xticks=positions,
        xticklabels=services,
        ylabel="Peak cgroup memory (MiB)",
        title="Includes startup and page-cache effects",
    )
    axes[0].legend(frameon=False)
    axes[1].set(
        xticks=positions,
        xticklabels=services,
        ylabel="Cumulative cgroup CPU seconds",
        title="Runs have different total durations",
    )
    figure.suptitle("Matched-workload resource observations", fontsize=17, color=NAVY)
    save(
        figure,
        "resource-observations",
        "Whole-run counters include startup, health checks, drain and idle periods. "
        "These observations do not establish isolated memory or CPU savings.",
    )


def main() -> None:
    """Validate aggregate scope, render charts and record public artifact hashes."""
    data = json.loads(DATA.read_text())
    assert all(
        r["rows"] == data["comparison_scope"]["rows"] == 29527
        for r in data["comparison"]
    )
    assert data["heldout"]["rows"] == 88581
    assert data["capacity"][-1]["sustainable_under_target"] is False
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "text.color": NAVY,
            "axes.labelcolor": NAVY,
            "axes.titlecolor": NAVY,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#cbd5e1",
            "axes.axisbelow": True,
            "axes.grid": True,
            "grid.color": "#e2e8f0",
            "grid.alpha": 0.6,
            "svg.fonttype": "none",
            "svg.hashsalt": "fraud-portfolio-v1",
        }
    )
    for build in (
        model_comparison,
        heldout_limits,
        serving_performance,
        persistence_projection,
        resources,
    ):
        build(data)
    manifest = {
        "source": str(DATA.relative_to(ROOT)),
        "source_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "matplotlib": matplotlib.__version__,
        "outputs": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(OUTPUT.iterdir())
            if p.suffix in {".svg", ".png"}
        },
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Rendered five chart pairs from reviewed aggregate metrics.")


if __name__ == "__main__":
    main()
