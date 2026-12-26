"""Training-only Phase 7C batch shape and CPU resource diagnostics."""

from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from fraud_detection.eda.access import repository_root
from fraud_detection.graph.architecture import load_graph_architecture
from fraud_detection.graph.sampling import (
    TemporalNeighborSampler,
    load_sampling_profiles,
)
from fraud_detection.graph.serialization import load_portable_views
from fraud_detection.models.hgnn import HGNN, load_hgnn_config
from fraud_detection.models.minibatch import build_training_batch
from fraud_detection.splitting.pipeline import sha256

BATCH_SIZES = (32, 64, 128, 256)


def _peak_rss_bytes() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def run_minibatch_diagnostics(root: Path) -> dict[str, Any]:
    """Benchmark fixed chronological training seeds without parameter updates."""
    started = time.perf_counter()
    bundle = load_portable_views(root)
    architecture = load_graph_architecture(root)
    config = load_hgnn_config(root)
    profile = load_sampling_profiles(root)["fanout_5"]
    sampler = TemporalNeighborSampler(bundle.temporal_index, profile)
    features = bundle.views["initial"]["txn"].x
    torch.manual_seed(42)
    model = HGNN(architecture, bundle.manifest["entity_counts"], 6, config).eval()
    structural_records = []
    runtime_records = []
    for size in BATCH_SIZES:
        # Each size spans the whole training chronology without choosing a train policy.
        references = np.linspace(
            0, features.shape[0] - 1, size, dtype=np.int64
        ).tolist()
        began = time.perf_counter()
        batch = build_training_batch(
            sampler,
            references,
            features,
            bundle.labels,
            architecture,
            batch_size=size,
            hops=2,
        )
        build_seconds = time.perf_counter() - began
        graph = batch.graph
        forward_edges = sum(
            graph[("txn", f"has_{name}", name)].edge_index.shape[1]
            for name in bundle.manifest["entity_counts"]
        )
        structural_records.append(
            {
                "batch_size": size,
                "seed_references": references,
                "transaction_nodes": graph["txn"].num_nodes,
                "entity_nodes": sum(
                    graph[name].num_nodes for name in bundle.manifest["entity_counts"]
                ),
                "directed_edges": forward_edges * 2,
                "minimum_component_transactions": int(
                    torch.diff(graph["txn"].ptr).min()
                ),
                "median_component_transactions": float(
                    torch.diff(graph["txn"].ptr).float().median()
                ),
                "maximum_component_transactions": int(
                    torch.diff(graph["txn"].ptr).max()
                ),
            }
        )
        model.zero_grad(set_to_none=True)
        began = time.perf_counter()
        logits = model(graph, batch.seed_indices).logits
        batch_forward = time.perf_counter() - began
        began = time.perf_counter()
        logits.sum().backward()
        batch_backward = time.perf_counter() - began
        batched_values = logits.detach().clone()
        batch_peak = _peak_rss_bytes()
        del graph, batch, logits

        single_values = []
        single_build = single_forward = single_backward = 0.0
        for reference in references:
            began = time.perf_counter()
            single = build_training_batch(
                sampler,
                [reference],
                features,
                bundle.labels,
                architecture,
                batch_size=1,
                hops=2,
            )
            single_build += time.perf_counter() - began
            model.zero_grad(set_to_none=True)
            began = time.perf_counter()
            output = model(single.graph, single.seed_indices).logits
            single_forward += time.perf_counter() - began
            began = time.perf_counter()
            output.sum().backward()
            single_backward += time.perf_counter() - began
            single_values.append(output.detach().item())
        max_logit_difference = float(
            torch.max(torch.abs(batched_values - torch.tensor(single_values)))
        )
        runtime_records.append(
            {
                "batch_size": size,
                "batched_build_seconds": round(build_seconds, 4),
                "batched_forward_seconds": round(batch_forward, 4),
                "batched_backward_seconds": round(batch_backward, 4),
                "independent_build_seconds": round(single_build, 4),
                "independent_forward_seconds": round(single_forward, 4),
                "independent_backward_seconds": round(single_backward, 4),
                "process_peak_after_batch_bytes": batch_peak,
                "process_peak_after_independent_bytes": _peak_rss_bytes(),
                "maximum_logit_difference": max_logit_difference,
            }
        )
        if not torch.allclose(
            batched_values, torch.tensor(single_values), rtol=1e-5, atol=1e-6
        ):
            raise RuntimeError(
                f"Batch size {size} changed seed predictions; "
                f"maximum absolute difference {max_logit_difference}"
            )

    summary: dict[str, Any] = {
        "schema_version": 1,
        "scope": "training_only_phase_7c_untrained_cpu_diagnostic",
        "status": "batch_sizes_and_fanout_unselected",
        "feature_variant": "initial",
        "hops": 2,
        "profile": profile.name,
        "profile_fanouts": dict(profile.fanouts),
        "random_seed": profile.random_seed,
        "model_seed": 42,
        "portable_manifest_sha256": sha256(
            root / "artifacts/graph/portable/manifest.json"
        ),
        "sampling_config_sha256": sha256(root / "configs/hgnn/temporal_sampling.yaml"),
        "hgnn_config_sha256": sha256(root / "configs/models/hgnn.yaml"),
        "records": structural_records,
    }
    directory = root / "artifacts/hgnn/minibatch"
    directory.mkdir(parents=True, exist_ok=True)
    summary_path = directory / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (directory / "run.json").write_text(
        json.dumps(
            {
                "runtime_seconds": round(time.perf_counter() - started, 3),
                "peak_rss_bytes": _peak_rss_bytes(),
                "measurements": runtime_records,
                "summary_bytes": summary_path.stat().st_size,
                "summary_sha256": sha256(summary_path),
                "torch_version": torch.__version__,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    return summary


def main() -> None:
    root = repository_root(Path.cwd())
    summary = run_minibatch_diagnostics(root)
    print(f"Benchmarked {len(summary['records'])} training-only batch sizes")


if __name__ == "__main__":
    main()
