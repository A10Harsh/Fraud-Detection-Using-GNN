"""Analyze only verified Phase 6B/6C training artifacts without rebuilding them."""

from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import scipy

from fraud_detection.eda.access import repository_root
from fraud_detection.graph.analytics import analyze_training_graph
from fraud_detection.graph.edge_pipeline import verify_edge_artifacts
from fraud_detection.graph.node_pipeline import verify_node_artifacts
from fraud_detection.splitting.pipeline import sha256


def run_graph_analysis(root: Path, *, minimum_support: int = 200) -> dict[str, Any]:
    """Save deterministic aggregate summaries and separate volatile run metrics."""
    started = time.perf_counter()
    node_path = root / "artifacts/graph/nodes/manifest.json"
    edge_path = root / "artifacts/graph/edges/manifest.json"
    node_manifest = verify_node_artifacts(root, node_path)
    edge_manifest = verify_edge_artifacts(root, edge_path)
    labels_path = root / node_manifest["files"]["labels"]["path"]
    labels = pl.read_parquet(labels_path)["isFraud"].to_numpy()
    entity_counts = {
        name: item["nodes"] for name, item in node_manifest["entity_counts"].items()
    }
    # Memory maps keep the 14 saved forward arrays out of Python lists of pairs.
    forward_edges = {
        name: np.load(root / edge_manifest["files"][name]["path"], mmap_mode="r")
        for name in entity_counts
    }
    results = analyze_training_graph(
        node_manifest["transaction_nodes"],
        entity_counts,
        forward_edges,
        labels,
        minimum_support=minimum_support,
    )
    summary: dict[str, Any] = {
        "schema_version": 1,
        "scope": "retrospective_full_training_structure_only",
        "node_manifest_sha256": sha256(node_path),
        "edge_manifest_sha256": sha256(edge_path),
        "labels_sha256": sha256(labels_path),
        "lock_sha256": sha256(root / "uv.lock"),
        "analysis_code_sha256": sha256(Path(__file__).with_name("analytics.py")),
        "pipeline_code_sha256": sha256(Path(__file__)),
        "numpy_version": np.__version__,
        "polars_version": pl.__version__,
        "scipy_version": scipy.__version__,
        **results,
    }
    directory = root / "artifacts/graph/analytics"
    directory.mkdir(parents=True, exist_ok=True)
    output_path = directory / "summary.json"
    output_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    (directory.parent / "analytics_run.json").write_text(
        json.dumps(
            {
                "runtime_seconds": round(time.perf_counter() - started, 3),
                "peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024,
                "summary_bytes": output_path.stat().st_size,
                "summary_sha256": sha256(output_path),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    root = repository_root(Path.cwd())
    summary = run_graph_analysis(root)
    print(
        f"Analyzed {summary['transaction_nodes']} transactions, "
        f"{summary['forward_edges']} forward associations and "
        f"{summary['components']['components']} components"
    )


if __name__ == "__main__":
    main()
