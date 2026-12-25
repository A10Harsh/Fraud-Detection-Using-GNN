"""Training-only Phase 7A diagnostics for proposed bounded temporal fanouts."""

from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from fraud_detection.eda.access import repository_root
from fraud_detection.graph.sampling import (
    TemporalNeighborSampler,
    load_sampling_profiles,
)
from fraud_detection.graph.serialization import load_portable_views
from fraud_detection.graph.temporal_pipeline import diagnostic_positions
from fraud_detection.splitting.pipeline import sha256

HUB_TYPES = ("card3", "addr2", "card6", "card4", "card5")


def _percentiles(values: list[int]) -> dict[str, float]:
    """Summarize only the five fixed diagnostic seeds, not the population."""
    return {
        "minimum": float(np.min(values)),
        "median": float(np.median(values)),
        "p90": float(np.percentile(values, 90)),
        "maximum": float(np.max(values)),
    }


def run_sampling_diagnostics(root: Path) -> dict[str, Any]:
    """Compare bounded local views with unrestricted counts, saving no labels."""
    started = time.perf_counter()
    bundle = load_portable_views(root)
    index = bundle.temporal_index
    profiles = load_sampling_profiles(root)
    positions = diagnostic_positions(index.training_count)
    unrestricted = []
    timings: dict[str, float] = {}
    for reference in positions:
        began = time.perf_counter()
        counts = index.two_hop_counts(
            int(index.offsets[reference]), index.training_associations(reference)
        )
        timings[f"unrestricted_count_{reference}"] = round(
            time.perf_counter() - began, 6
        )
        unrestricted.append(
            {"position": reference, "offset": int(index.offsets[reference]), **counts}
        )

    samples: dict[str, dict[str, Any]] = {}
    for profile_name, profile in profiles.items():
        engine = TemporalNeighborSampler(index, profile)
        samples[profile_name] = {}
        for hops in (2, 4):
            records = []
            began = time.perf_counter()
            for reference, baseline in zip(positions, unrestricted, strict=True):
                sampled = engine.sample_training(reference, hops=hops)
                graph = sampled.graph
                directed_edges = sum(
                    edges.shape[1] for edges in graph.edge_indices.values()
                )
                records.append(
                    {
                        "position": reference,
                        "historical_transactions": graph.historical_transactions,
                        "entity_nodes": sum(
                            ids.size for ids in graph.entity_indices.values()
                        ),
                        "directed_edges": directed_edges,
                        "eligible_candidate_walks": graph.candidate_walks,
                        "selected_walks": sampled.selected_walks,
                        "unique_coverage_of_unrestricted_two_hop": (
                            round(
                                graph.historical_transactions
                                / baseline["eligible_unique_transactions"],
                                8,
                            )
                            if hops == 2 and baseline["eligible_unique_transactions"]
                            else None
                        ),
                        "expansions_by_relation": {
                            name: {
                                "eligible": sum(
                                    item.eligible_count
                                    for item in sampled.expansions
                                    if item.entity_type == name
                                ),
                                "selected": sum(
                                    item.selected_references.size
                                    for item in sampled.expansions
                                    if item.entity_type == name
                                ),
                            }
                            for name in index.entity_counts
                        },
                    }
                )
            timings[f"{profile_name}_{hops}_hops"] = round(
                time.perf_counter() - began, 6
            )
            samples[profile_name][f"{hops}_hops"] = {
                "seeds": records,
                "historical_transaction_percentiles": _percentiles(
                    [item["historical_transactions"] for item in records]
                ),
                "directed_edge_percentiles": _percentiles(
                    [item["directed_edges"] for item in records]
                ),
            }

    hubs = {}
    for name in HUB_TYPES:
        adjacency = index.adjacency[name]
        degrees = np.diff(adjacency.indptr)
        entity_index = int(np.argmax(degrees))
        middle_start, middle_stop = adjacency.eligible_range(
            entity_index, unrestricted[2]["offset"]
        )
        last_start, last_stop = adjacency.eligible_range(
            entity_index, unrestricted[-1]["offset"]
        )
        hubs[name] = {
            "maximum_static_degree": int(degrees[entity_index]),
            "eligible_at_middle_seed": middle_stop - middle_start,
            "eligible_at_last_seed": last_stop - last_start,
        }
    summary: dict[str, Any] = {
        "schema_version": 1,
        "scope": "training_only_structural_sampling_diagnostics",
        "status": "proposed_fanouts_not_selected",
        "portable_manifest_sha256": sha256(
            root / "artifacts/graph/portable/manifest.json"
        ),
        "phase6d_summary_sha256": sha256(
            root / "artifacts/graph/analytics/summary.json"
        ),
        "sampling_config_sha256": sha256(root / "configs/hgnn/temporal_sampling.yaml"),
        "sampling_code_sha256": sha256(Path(__file__).with_name("sampling.py")),
        "pipeline_code_sha256": sha256(Path(__file__)),
        "numpy_version": np.__version__,
        "feature_dimensions": {
            name: view["txn"].x.shape[1] for name, view in bundle.views.items()
        },
        "sample_positions": positions,
        "unrestricted_two_hop": unrestricted,
        "profiles": samples,
        "profile_fanouts": {
            name: dict(profile.fanouts) for name, profile in profiles.items()
        },
        "random_seed": next(iter(profiles.values())).random_seed,
        "high_degree_relations": hubs,
        "risk_status": "all_15_open_model_level_leakage_unverified",
    }
    directory = root / "artifacts/hgnn/sampling"
    directory.mkdir(parents=True, exist_ok=True)
    summary_path = directory / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    (directory / "run.json").write_text(
        json.dumps(
            {
                "runtime_seconds": round(time.perf_counter() - started, 3),
                "peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024,
                "timings_seconds": timings,
                "summary_bytes": summary_path.stat().st_size,
                "summary_sha256": sha256(summary_path),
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
    summary = run_sampling_diagnostics(root)
    print(
        f"Compared {len(summary['sample_positions'])} training seeds with "
        f"{len(summary['profiles'])} proposed fanout profiles"
    )


if __name__ == "__main__":
    main()
