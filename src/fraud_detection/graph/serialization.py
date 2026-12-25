"""Portable, checksummed graph bundle over existing Parquet and NumPy artifacts."""

from __future__ import annotations

import json
import resource
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from fraud_detection.eda.access import repository_root
from fraud_detection.features.contracts import ENTITY_TYPES
from fraud_detection.graph.architecture import (
    EdgeType,
    EntitySource,
    GraphArchitecture,
    load_graph_architecture,
)
from fraud_detection.graph.assembly import GraphTopology, assemble_graph_view
from fraud_detection.graph.edge_pipeline import verify_edge_artifacts
from fraud_detection.graph.edges import (
    EdgeConstructionError,
    reverse_edges,
    validate_forward_edges,
)
from fraud_detection.graph.node_pipeline import verify_node_artifacts
from fraud_detection.graph.nodes import EntityVocabulary
from fraud_detection.graph.temporal import TemporalGraphIndex
from fraud_detection.ingestion.schema import expected_schema
from fraud_detection.splitting.pipeline import sha256

if TYPE_CHECKING:
    import torch
    from torch_geometric.data import HeteroData


@dataclass(frozen=True)
class PortableGraphBundle:
    """Two CPU feature views with shared edge tensors and separate labels."""

    views: dict[str, HeteroData]
    labels: torch.Tensor
    temporal_index: TemporalGraphIndex
    manifest: dict[str, Any]


def _record(root: Path, path: Path) -> dict[str, str | int]:
    return {
        "path": str(path.relative_to(root)),
        "sha256": sha256(path),
        "bytes": path.stat().st_size,
    }


def _architecture_from_manifest(manifest: dict[str, Any]) -> GraphArchitecture:
    entities = tuple(EntitySource(**item) for item in manifest["entities"])
    source_dtypes = {
        **expected_schema("transaction", "train"),
        **expected_schema("identity", "train"),
    }
    if (
        len(entities) != 14
        or {item.node_type for item in entities} != set(ENTITY_TYPES.values())
        or any(
            ENTITY_TYPES.get(item.source_column) != item.node_type for item in entities
        )
        or any(
            item.kind
            != (
                "string"
                if source_dtypes[item.source_column] == pl.String
                else "integer"
            )
            for item in entities
        )
    ):
        raise EdgeConstructionError("Portable entity schema changed")
    edge_types: list[EdgeType] = []
    for entity in entities:
        name = entity.node_type
        edge_types.extend(
            (("txn", f"has_{name}", name), (name, f"rev_has_{name}", "txn"))
        )
    return GraphArchitecture(
        entities,
        ("txn", *(item.node_type for item in entities)),
        tuple(edge_types),
        {
            f"hgnn_{name}": tuple(item["names"])
            for name, item in manifest["features"].items()
        },
    )


def build_portable_manifest(root: Path) -> dict[str, Any]:
    """Record existing training artifacts without copying topology or raw splits."""
    import torch
    import torch_geometric

    started = time.perf_counter()
    architecture = load_graph_architecture(root)
    node_path = root / "artifacts/graph/nodes/manifest.json"
    edge_path = root / "artifacts/graph/edges/manifest.json"
    nodes = verify_node_artifacts(root, node_path)
    edges = verify_edge_artifacts(root, edge_path)
    files = {
        key: _record(root, root / nodes["files"][key]["path"])
        for key in ("transactions", "labels")
    }
    for entity in architecture.entities:
        name = entity.node_type
        files[f"vocab_{name}"] = _record(root, root / nodes["files"][name]["path"])
        files[f"edge_{name}"] = _record(root, root / edges["files"][name]["path"])
    for variant in ("initial", "expanded"):
        files[f"feature_{variant}"] = _record(
            root, root / nodes["features"][variant]["matrix_path"]
        )
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "scope": "training_structure_only_not_causal_message_passing",
        "transaction_nodes": nodes["transaction_nodes"],
        "entity_counts": {
            name: item["nodes"] for name, item in nodes["entity_counts"].items()
        },
        "entities": [vars(entity) for entity in architecture.entities],
        "features": {
            variant: {
                "names": nodes["features"][variant]["feature_names"],
                "dimensions": nodes["features"][variant]["dimensions"],
                "training_alignment_sha256": nodes["features"][variant][
                    "alignment_sha256"
                ],
            }
            for variant in ("initial", "expanded")
        },
        "training_sha256": nodes["training_sha256"],
        "node_manifest_sha256": sha256(node_path),
        "edge_manifest_sha256": sha256(edge_path),
        "uv_lock_sha256": sha256(root / "uv.lock"),
        "versions": {
            "python": f"{sys.version_info.major}.{sys.version_info.minor}",
            "numpy": np.__version__,
            "polars": pl.__version__,
            "torch": torch.__version__,
            "torch_geometric": torch_geometric.__version__,
        },
        "time_rule": "strictly_earlier_raw_TransactionDT",
        "files": files,
    }
    path = root / "artifacts/graph/portable/manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    verify_portable_manifest(root, path)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    (path.parent.parent / "portable_run.json").write_text(
        json.dumps(
            {
                "runtime_seconds": round(time.perf_counter() - started, 3),
                "peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024,
                "manifest_bytes": path.stat().st_size,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return manifest


def verify_portable_manifest(root: Path, path: Path) -> dict[str, Any]:
    """Verify a copied bundle without reading source data or fitted pipelines."""
    import torch
    import torch_geometric

    manifest = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "schema_version",
        "scope",
        "transaction_nodes",
        "entity_counts",
        "entities",
        "features",
        "training_sha256",
        "node_manifest_sha256",
        "edge_manifest_sha256",
        "uv_lock_sha256",
        "versions",
        "time_rule",
        "files",
    }
    if set(manifest) != required:
        raise EdgeConstructionError("Portable graph manifest keys changed")
    architecture = _architecture_from_manifest(manifest)
    names = {item.node_type for item in architecture.entities}
    expected_files = {"transactions", "labels", "feature_initial", "feature_expanded"}
    expected_files |= {f"vocab_{name}" for name in names}
    expected_files |= {f"edge_{name}" for name in names}
    if (
        manifest["schema_version"] != 1
        or manifest["scope"] != "training_structure_only_not_causal_message_passing"
        or set(manifest["files"]) != expected_files
        or set(manifest["entity_counts"]) != names
        or set(manifest["features"]) != {"initial", "expanded"}
        or manifest["time_rule"] != "strictly_earlier_raw_TransactionDT"
    ):
        raise EdgeConstructionError("Portable graph manifest schema changed")
    installed = {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "numpy": np.__version__,
        "polars": pl.__version__,
        "torch": torch.__version__.split("+")[0],
        "torch_geometric": torch_geometric.__version__,
    }
    recorded = {
        **manifest["versions"],
        "torch": manifest["versions"]["torch"].split("+")[0],
    }
    if recorded != installed or sha256(root / "uv.lock") != manifest["uv_lock_sha256"]:
        raise EdgeConstructionError(
            "Portable graph dependency versions or lock changed"
        )
    for item in manifest["files"].values():
        target = (root / item["path"]).resolve()
        if not target.is_relative_to(root.resolve()) or not target.is_file():
            raise EdgeConstructionError(
                "Portable graph file escapes bundle root or is missing"
            )
        if target.stat().st_size != item["bytes"] or sha256(target) != item["sha256"]:
            raise EdgeConstructionError(
                f"Portable graph checksum changed: {item['path']}"
            )
    files = manifest["files"]
    transactions = pl.read_parquet(root / files["transactions"]["path"])
    labels = pl.read_parquet(root / files["labels"]["path"])
    count = manifest["transaction_nodes"]
    if (
        transactions.columns != ["node_index", "TransactionID", "TransactionDT"]
        or transactions.height != count
        or count <= 0
        or transactions["node_index"].to_list() != list(range(count))
        or transactions["TransactionID"].null_count()
        or transactions["TransactionID"].n_unique() != count
        or transactions["TransactionDT"].null_count()
        or not np.array_equal(
            np.lexsort(
                (
                    transactions["TransactionID"].to_numpy(),
                    transactions["TransactionDT"].to_numpy(),
                )
            ),
            np.arange(count),
        )
        or labels.columns != ["node_index", "isFraud"]
        or labels.height != count
        or not labels["node_index"].equals(transactions["node_index"])
        or labels["isFraud"].null_count()
        or set(labels["isFraud"].unique().to_list()) - {0, 1}
    ):
        raise EdgeConstructionError("Portable transaction or label alignment changed")
    for variant, dimension in (("initial", 6), ("expanded", 10)):
        info = manifest["features"][variant]
        matrix = pl.read_parquet(root / files[f"feature_{variant}"]["path"])
        if (
            info["dimensions"] != dimension
            or len(info["names"]) != dimension
            or matrix.columns != info["names"]
            or matrix.height != count
            or any(dtype != pl.Float64 for dtype in matrix.dtypes)
        ):
            raise EdgeConstructionError(f"Portable {variant} feature contract changed")
    for entity in architecture.entities:
        name = entity.node_type
        vocab = pl.read_parquet(root / files[f"vocab_{name}"]["path"])
        entity_count = manifest["entity_counts"][name]
        if (
            vocab.columns != ["node_index", "normalized_token"]
            or vocab.height != entity_count
            or vocab["node_index"].to_list() != list(range(entity_count))
            or vocab["normalized_token"].null_count()
            or vocab["normalized_token"].n_unique() != entity_count
            or vocab["normalized_token"].to_list()
            != sorted(vocab["normalized_token"].to_list())
        ):
            raise EdgeConstructionError(f"{name}: portable typed vocabulary changed")
        forward = np.load(root / files[f"edge_{name}"]["path"], allow_pickle=False)
        validate_forward_edges(forward, count, entity_count)
    return manifest


def load_portable_views(root: Path, path: Path | None = None) -> PortableGraphBundle:
    """Reconstruct both CPU PyG views and a time index from one portable bundle."""
    import torch

    manifest_path = path or root / "artifacts/graph/portable/manifest.json"
    manifest = verify_portable_manifest(root, manifest_path)
    architecture = _architecture_from_manifest(manifest)
    files = manifest["files"]
    transactions = pl.read_parquet(root / files["transactions"]["path"])
    labels = pl.read_parquet(root / files["labels"]["path"])
    offsets = transactions["TransactionDT"].to_numpy().astype(np.int64, copy=True)
    times = torch.from_numpy(offsets)
    entity_indices: dict[str, torch.Tensor] = {}
    edge_indices: dict[EdgeType, torch.Tensor] = {}
    edge_times: dict[EdgeType, torch.Tensor] = {}
    forward_arrays: dict[str, np.ndarray] = {}
    vocabularies: dict[str, EntityVocabulary] = {}
    for entity in architecture.entities:
        name = entity.node_type
        vocab = pl.read_parquet(root / files[f"vocab_{name}"]["path"])
        vocabularies[name] = EntityVocabulary(
            entity,
            dict(zip(vocab["normalized_token"], vocab["node_index"], strict=True)),
        )
        entity_indices[name] = torch.arange(
            manifest["entity_counts"][name], dtype=torch.long
        )
        forward_array = np.load(
            root / files[f"edge_{name}"]["path"], allow_pickle=False
        )
        forward_arrays[name] = forward_array
        forward_type = ("txn", f"has_{name}", name)
        reverse_type = (name, f"rev_has_{name}", "txn")
        edge_indices[forward_type] = torch.from_numpy(forward_array)
        edge_indices[reverse_type] = torch.from_numpy(reverse_edges(forward_array))
        edge_time = times[edge_indices[forward_type][0]]
        edge_times[forward_type] = edge_time
        edge_times[reverse_type] = edge_time
    topology = GraphTopology(
        torch.from_numpy(
            transactions["TransactionID"].to_numpy().astype(np.int64, copy=True)
        ),
        times,
        torch.from_numpy(labels["isFraud"].to_numpy().astype(np.int64, copy=True)),
        entity_indices,
        edge_indices,
        edge_times,
    )
    views = {}
    for variant in ("initial", "expanded"):
        matrix = pl.read_parquet(root / files[f"feature_{variant}"]["path"])
        views[variant] = assemble_graph_view(
            architecture,
            topology,
            matrix.to_numpy().astype(np.float32),
            manifest["features"][variant]["dimensions"],
        )
    index = TemporalGraphIndex(
        offsets, forward_arrays, manifest["entity_counts"], vocabularies
    )
    return PortableGraphBundle(views, topology.labels, index, manifest)


def main() -> None:
    root = repository_root(Path.cwd())
    manifest = build_portable_manifest(root)
    print(f"Recorded {len(manifest['files'])} portable graph files")


if __name__ == "__main__":
    main()
