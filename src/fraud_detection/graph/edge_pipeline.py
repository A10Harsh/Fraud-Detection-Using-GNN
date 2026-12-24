"""Build checksummed Phase 6C edge arrays from the verified training nodes."""

from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from fraud_detection.eda.access import repository_root
from fraud_detection.features.inventory import training_source
from fraud_detection.graph.architecture import load_graph_architecture
from fraud_detection.graph.edges import (
    EdgeConstructionError,
    build_forward_edges,
    validate_forward_edges,
)
from fraud_detection.graph.node_pipeline import verify_node_artifacts
from fraud_detection.graph.nodes import EntityVocabulary
from fraud_detection.splitting.pipeline import sha256


def _record(path: Path, root: Path) -> dict[str, Any]:
    return {
        "path": str(path.relative_to(root)),
        "sha256": sha256(path),
        "bytes": path.stat().st_size,
    }


def build_edge_artifacts(root: Path) -> dict[str, Any]:
    """Write only 14 forward arrays; reverse edges are exact transposes in memory."""
    started = time.perf_counter()
    architecture = load_graph_architecture(root)
    node_path = root / "artifacts/graph/nodes/manifest.json"
    node_manifest = verify_node_artifacts(root, node_path)
    source, _, train_hash = training_source(root)
    if train_hash != node_manifest["training_sha256"]:
        raise EdgeConstructionError("Node and edge training fingerprints differ")
    transactions = pl.read_parquet(
        root / node_manifest["files"]["transactions"]["path"]
    )
    offsets = transactions["TransactionDT"].to_numpy().astype(np.int64, copy=False)
    directory = root / "artifacts/graph/edges"
    directory.mkdir(parents=True, exist_ok=True)
    offsets_path = directory / "transaction_offsets.npy"
    np.save(offsets_path, offsets, allow_pickle=False)
    files: dict[str, dict[str, Any]] = {
        "transaction_offsets": _record(offsets_path, root)
    }
    relations: dict[str, dict[str, Any]] = {}
    for entity in architecture.entities:
        # The source ID check prevents associating a value with the wrong node row.
        rows = source.select("TransactionID", entity.source_column).collect()
        if not rows["TransactionID"].equals(transactions["TransactionID"]):
            raise EdgeConstructionError(
                f"{entity.node_type}: source row order differs from node mapping"
            )
        vocabulary_path = root / node_manifest["files"][entity.node_type]["path"]
        fitted = pl.read_parquet(vocabulary_path)
        vocabulary = EntityVocabulary(
            entity,
            dict(zip(fitted["normalized_token"], fitted["node_index"], strict=True)),
        )
        forward = build_forward_edges(rows[entity.source_column], vocabulary)
        validate_forward_edges(
            forward,
            transactions.height,
            node_manifest["entity_counts"][entity.node_type]["nodes"],
        )
        expected = node_manifest["entity_counts"][entity.node_type]["observed_rows"]
        if forward.shape[1] != expected:
            raise EdgeConstructionError(
                f"{entity.node_type}: edge count differs from observed rows"
            )
        path = directory / f"has_{entity.node_type}.npy"
        np.save(path, forward, allow_pickle=False)
        files[entity.node_type] = _record(path, root)
        relations[entity.node_type] = {
            "forward": ["txn", f"has_{entity.node_type}", entity.node_type],
            "reverse": [entity.node_type, f"rev_has_{entity.node_type}", "txn"],
            "edges_each_direction": expected,
        }
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "status": "full_training_structure_only",
        "training_sha256": train_hash,
        "node_manifest_sha256": sha256(node_path),
        "architecture_sha256": node_manifest["architecture_sha256"],
        "lock_sha256": sha256(root / "uv.lock"),
        "numpy_version": np.__version__,
        "polars_version": pl.__version__,
        "transaction_nodes": transactions.height,
        "entity_nodes": node_manifest["total_entity_nodes"],
        "forward_relations": 14,
        "reverse_relations": 14,
        "forward_edges": sum(
            item["edges_each_direction"] for item in relations.values()
        ),
        "relations": relations,
        "files": files,
        "temporal_rule": "strictly_earlier_per_seed_at_every_hop",
        "tied_offsets": "batch_before_update",
    }
    manifest_path = directory / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    verify_edge_artifacts(root, manifest_path)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    (directory.parent / "edge_run.json").write_text(
        json.dumps(
            {
                "runtime_seconds": round(time.perf_counter() - started, 3),
                "peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024,
                "artifact_bytes": sum(item["bytes"] for item in files.values())
                + manifest_path.stat().st_size,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return manifest


def verify_edge_artifacts(root: Path, manifest_path: Path) -> dict[str, Any]:
    """Check fingerprints, typed bounds, temporal offsets and serialized hashes."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    architecture = load_graph_architecture(root)
    node_path = root / "artifacts/graph/nodes/manifest.json"
    node_manifest = verify_node_artifacts(root, node_path)
    if (
        manifest["schema_version"] != 1
        or manifest["status"] != "full_training_structure_only"
        or manifest["node_manifest_sha256"] != sha256(node_path)
        or manifest["training_sha256"] != node_manifest["training_sha256"]
        or manifest["architecture_sha256"] != node_manifest["architecture_sha256"]
        or manifest["lock_sha256"] != sha256(root / "uv.lock")
        or manifest["numpy_version"] != np.__version__
        or manifest["polars_version"] != pl.__version__
        or manifest["forward_relations"] != 14
        or manifest["reverse_relations"] != 14
        or manifest["transaction_nodes"] != node_manifest["transaction_nodes"]
        or manifest["entity_nodes"] != node_manifest["total_entity_nodes"]
        or manifest["temporal_rule"] != "strictly_earlier_per_seed_at_every_hop"
        or manifest["tied_offsets"] != "batch_before_update"
        or set(manifest["relations"])
        != {entity.node_type for entity in architecture.entities}
    ):
        raise EdgeConstructionError("Edge manifest provenance or schema changed")
    for item in manifest["files"].values():
        path = root / item["path"]
        if sha256(path) != item["sha256"] or path.stat().st_size != item["bytes"]:
            raise EdgeConstructionError(f"Edge artifact checksum changed: {path}")
    offsets = np.load(
        root / manifest["files"]["transaction_offsets"]["path"], allow_pickle=False
    )
    transactions = pl.read_parquet(
        root / node_manifest["files"]["transactions"]["path"]
    )
    if (
        offsets.dtype != np.int64
        or offsets.shape != (transactions.height,)
        or not np.array_equal(offsets, transactions["TransactionDT"].to_numpy())
    ):
        raise EdgeConstructionError("Transaction offsets differ from node metadata")
    total = 0
    for entity in architecture.entities:
        name = entity.node_type
        relation = manifest["relations"][name]
        if relation["forward"] != ["txn", f"has_{name}", name] or relation[
            "reverse"
        ] != [name, f"rev_has_{name}", "txn"]:
            raise EdgeConstructionError(f"{name}: relation type changed")
        forward = np.load(root / manifest["files"][name]["path"], allow_pickle=False)
        validate_forward_edges(
            forward, transactions.height, node_manifest["entity_counts"][name]["nodes"]
        )
        if forward.shape[1] != relation["edges_each_direction"]:
            raise EdgeConstructionError(f"{name}: edge count changed")
        total += forward.shape[1]
    if total != manifest["forward_edges"]:
        raise EdgeConstructionError("Total forward edge count changed")
    return manifest


def main() -> None:
    root = repository_root(Path.cwd())
    manifest = build_edge_artifacts(root)
    print(f"Built {manifest['forward_edges']} forward and reverse edge pairs")


if __name__ == "__main__":
    main()
