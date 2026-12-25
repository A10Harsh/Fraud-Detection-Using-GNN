"""Reproducible structural diagnostics for Phase 6E temporal retrieval."""

from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from fraud_detection.eda.access import repository_root
from fraud_detection.graph.architecture import load_graph_architecture
from fraud_detection.graph.temporal import load_training_temporal_index
from fraud_detection.graph.temporal_replay import (
    TemporalValidationReplay,
    load_validation_rows,
    validation_batches,
)
from fraud_detection.splitting.pipeline import sha256


def diagnostic_positions(count: int) -> list[int]:
    """Choose reproducible coverage points, not a graph sampling policy."""
    return sorted({0, count // 4, count // 2, 3 * count // 4, count - 1})


def build_temporal_diagnostics(root: Path) -> dict[str, Any]:
    """Replay validation chronologically and save aggregate structural evidence."""
    started = time.perf_counter()
    index = load_training_temporal_index(root)
    rows = load_validation_rows(root, index)
    replay = TemporalValidationReplay(index)
    architecture = load_graph_architecture(root)
    train_samples = []
    for reference in diagnostic_positions(index.training_count):
        counts = index.two_hop_counts(
            int(index.offsets[reference]), index.training_associations(reference)
        )
        train_samples.append({"position": reference, **counts})

    validation_samples = []
    selected = set(diagnostic_positions(rows.height))
    states = {"known": 0, "missing": 0, "unseen": 0}
    batch_count = tied_batches = 0
    for batch in validation_batches(rows, replay):
        batch_count += 1
        tied_batches += len(batch) > 1
        for seed in batch:
            for state, count in seed.state_counts.items():
                states[state] += count
            position = seed.reference - index.training_count
            if position in selected:
                validation_samples.append(
                    {"position": position, **replay.diagnose_seed(seed)}
                )
        # Equal-offset validation rows become history only after every row is scored.
        replay.commit_batch(batch)
    if len(validation_samples) != len(selected):
        raise RuntimeError("Validation diagnostic positions were not all visited")

    hubs = []
    final_offset = int(index.offsets[-1])
    for name, adjacency in index.adjacency.items():
        degrees = np.diff(adjacency.indptr)
        hub = int(np.argmax(degrees))
        hubs.append(
            {
                "entity_type": name,
                "static_degree": int(degrees[hub]),
                "eligible_at_last_training_offset": int(
                    adjacency.prior(hub, final_offset).size
                ),
            }
        )
    hubs.sort(key=lambda item: (-item["static_degree"], item["entity_type"]))

    summary: dict[str, Any] = {
        "schema_version": 1,
        "scope": "structural_temporal_validation_only",
        "train_transactions": index.training_count,
        "validation_transactions": rows.height,
        "training_sha256": sha256(root / "data/splits/train.parquet"),
        "validation_sha256": sha256(root / "data/splits/validation.parquet"),
        "node_manifest_sha256": sha256(root / "artifacts/graph/nodes/manifest.json"),
        "edge_manifest_sha256": sha256(root / "artifacts/graph/edges/manifest.json"),
        "feature_dimensions": {
            variant: len(architecture.transaction_vectors[f"hgnn_{variant}"])
            for variant in ("initial", "expanded")
        },
        "cutoff_rule": "strictly_earlier_raw_TransactionDT_at_every_hop",
        "tie_rule": "score_batch_before_history_update",
        "training_samples": train_samples,
        "validation_samples": validation_samples,
        "validation_lookup_states": states,
        "validation_timestamp_batches": batch_count,
        "validation_tied_batches": tied_batches,
        "largest_typed_hubs": hubs[:5],
        "risk_status": "open_pending_model_level_message_passing_checks",
    }
    destination = root / "artifacts/graph/temporal"
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    run = {
        "runtime_seconds": round(time.perf_counter() - started, 3),
        "peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024,
    }
    (destination / "run.json").write_text(
        json.dumps(run, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    root = repository_root(Path.cwd())
    summary = build_temporal_diagnostics(root)
    print(
        f"Validated {summary['train_transactions']} training and "
        f"{summary['validation_transactions']} validation transaction positions"
    )


if __name__ == "__main__":
    main()
