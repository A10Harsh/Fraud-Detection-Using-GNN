"""Disposable bounded AGAEP optimizer-step resource probes, not training runs."""

from __future__ import annotations

import resource
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from fraud_detection.graph.architecture import load_graph_architecture
from fraud_detection.graph.sampling import (
    TemporalNeighborSampler,
    load_sampling_profiles,
)
from fraud_detection.graph.serialization import load_portable_views
from fraud_detection.models.agaep_contract import AGAEPContractError, load_agaep_config
from fraud_detection.models.agaep_generator import EdgeTypeAttentionGenerator
from fraud_detection.models.agaep_training import alternating_step
from fraud_detection.models.agaep_training_config import load_agaep_training_config
from fraud_detection.models.hgnn import HGNN, load_hgnn_config
from fraud_detection.models.hgnn_remote_bundle import verify_remote_bundle
from fraud_detection.models.hgnn_training import select_device
from fraud_detection.models.minibatch import build_training_batch


def benchmark_agaep_steps(
    root: Path,
    *,
    feature_variant: str,
    device_name: str,
    batch_sizes: tuple[int, ...] = (32, 64, 128, 256),
    fanout_profiles: tuple[str, ...] = ("fanout_5", "fanout_10", "fanout_20"),
) -> list[dict[str, object]]:
    """Measure sampling plus one discarded G/D update for each requested setting.

    Models are reset per probe. The full CPU graph and index remain host resident;
    only each independently sampled mini-batch moves to the selected device.
    """
    if (
        feature_variant not in {"initial", "expanded"}
        or not batch_sizes
        or not fanout_profiles
        or any(size not in {32, 64, 128, 256} for size in batch_sizes)
        or any(
            name not in {"fanout_5", "fanout_10", "fanout_20"}
            for name in fanout_profiles
        )
        or len(set(batch_sizes)) != len(batch_sizes)
        or len(set(fanout_profiles)) != len(fanout_profiles)
    ):
        raise AGAEPContractError("Unknown bounded benchmark setting")
    verify_remote_bundle(root)
    bundle = load_portable_views(root)
    architecture = load_graph_architecture(root)
    profiles = load_sampling_profiles(root)
    proposal = load_agaep_training_config(root)
    device = select_device(device_name)
    features = bundle.views[feature_variant]["txn"].x
    results = []
    for name in fanout_profiles:
        sampler = TemporalNeighborSampler(bundle.temporal_index, profiles[name])
        for size in batch_sizes:
            if size > sampler.index.training_count:
                raise AGAEPContractError("Benchmark size exceeds training graph")
            references = np.linspace(
                0, sampler.index.training_count - 1, size, dtype=np.int64
            ).tolist()
            torch.manual_seed(proposal.random_seed)
            discriminator = HGNN(
                architecture,
                bundle.manifest["entity_counts"],
                features.shape[1],
                load_hgnn_config(root),
            ).to(device)
            generator = EdgeTypeAttentionGenerator(
                architecture, load_agaep_config(root)
            ).to(device)
            d_optimizer = torch.optim.AdamW(
                discriminator.parameters(), lr=proposal.discriminator_learning_rate
            )
            g_optimizer = torch.optim.AdamW(
                generator.parameters(), lr=proposal.generator_learning_rate
            )
            config = replace(
                proposal,
                feature_variant=feature_variant,
                fanout_profile=name,
                batch_size=size,
                device=device_name,
            )
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            started = time.perf_counter()
            batch = build_training_batch(
                sampler,
                references,
                features,
                bundle.labels,
                architecture,
                batch_size=size,
                hops=config.hops,
            )
            sampled_seconds = time.perf_counter() - started
            started = time.perf_counter()
            step = alternating_step(
                discriminator,
                generator,
                batch,
                architecture,
                bundle.manifest["entity_counts"],
                config,
                d_optimizer,
                g_optimizer,
                random_seed=config.random_seed,
                device=device,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            update_seconds = time.perf_counter() - started
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            results.append(
                {
                    "fanout_profile": name,
                    "batch_size": size,
                    "nodes": batch.graph.num_nodes,
                    "directed_edges": batch.graph.num_edges,
                    "candidate_edges": step.candidate_edges,
                    "sample_seconds": sampled_seconds,
                    "update_seconds": update_seconds,
                    "gpu_peak_allocated_bytes": (
                        torch.cuda.max_memory_allocated(device)
                        if device.type == "cuda"
                        else None
                    ),
                    "process_peak_rss_bytes": (
                        peak if sys.platform == "darwin" else peak * 1024
                    ),
                }
            )
            del batch, discriminator, generator, d_optimizer, g_optimizer
    return results
