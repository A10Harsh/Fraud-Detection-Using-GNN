"""PyG HeteroData views over one verified, full-training graph topology."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from fraud_detection.graph.architecture import (
    EdgeType,
    GraphArchitecture,
    load_graph_architecture,
)
from fraud_detection.graph.edge_pipeline import verify_edge_artifacts
from fraud_detection.graph.edges import EdgeConstructionError, reverse_edges
from fraud_detection.graph.node_pipeline import verify_node_artifacts

if TYPE_CHECKING:
    import torch
    from torch_geometric.data import HeteroData


@dataclass(frozen=True)
class GraphTopology:
    """Tensor structure shared by initial and expanded feature views."""

    transaction_id: torch.Tensor
    transaction_dt: torch.Tensor
    labels: torch.Tensor
    entity_indices: dict[str, torch.Tensor]
    edge_indices: dict[EdgeType, torch.Tensor]
    edge_times: dict[EdgeType, torch.Tensor]


def load_graph_topology(root: Path) -> GraphTopology:
    """Load verified typed edges, including exact reverse and time metadata."""
    import torch

    edge_manifest = verify_edge_artifacts(
        root, root / "artifacts/graph/edges/manifest.json"
    )
    node_manifest = verify_node_artifacts(
        root, root / "artifacts/graph/nodes/manifest.json"
    )
    architecture = load_graph_architecture(root)
    transactions = pl.read_parquet(
        root / node_manifest["files"]["transactions"]["path"]
    )
    labels = pl.read_parquet(root / node_manifest["files"]["labels"]["path"])
    transaction_dt = torch.from_numpy(
        transactions["TransactionDT"].to_numpy().astype(np.int64, copy=False)
    )
    edge_indices: dict[EdgeType, torch.Tensor] = {}
    edge_times: dict[EdgeType, torch.Tensor] = {}
    entity_indices: dict[str, torch.Tensor] = {}
    for entity_position, entity in enumerate(architecture.entities):
        name = entity.node_type
        count = node_manifest["entity_counts"][name]["nodes"]
        entity_indices[name] = torch.arange(count, dtype=torch.long)
        forward_array = np.load(
            root / edge_manifest["files"][name]["path"], allow_pickle=False
        )
        forward = torch.from_numpy(forward_array)
        reverse = torch.from_numpy(reverse_edges(forward_array))
        forward_type, reverse_type = architecture.edge_types[
            entity_position * 2 : entity_position * 2 + 2
        ]
        edge_indices[forward_type] = forward
        edge_indices[reverse_type] = reverse
        # Every edge is available only at its transaction's raw relative offset.
        edge_time = transaction_dt[forward[0]]
        edge_times[forward_type] = edge_time
        edge_times[reverse_type] = edge_time
    return GraphTopology(
        transaction_id=torch.from_numpy(
            transactions["TransactionID"].to_numpy().astype(np.int64, copy=False)
        ),
        transaction_dt=transaction_dt,
        labels=torch.from_numpy(labels["isFraud"].to_numpy().astype(np.int64)),
        entity_indices=entity_indices,
        edge_indices=edge_indices,
        edge_times=edge_times,
    )


def assemble_heterodata(
    root: Path, topology: GraphTopology, variant: str
) -> HeteroData:
    """Attach one validated transaction matrix to the shared 15/28 topology."""
    if variant not in {"initial", "expanded"}:
        raise EdgeConstructionError("Graph feature variant must be initial or expanded")
    architecture = load_graph_architecture(root)
    node_manifest = verify_node_artifacts(
        root, root / "artifacts/graph/nodes/manifest.json"
    )
    feature_info = node_manifest["features"][variant]
    matrix = pl.read_parquet(root / feature_info["matrix_path"])
    return assemble_graph_view(
        architecture,
        topology,
        matrix.to_numpy().astype(np.float32),
        feature_info["dimensions"],
    )


def assemble_graph_view(
    architecture: GraphArchitecture,
    topology: GraphTopology,
    matrix: np.ndarray,
    feature_dimensions: int,
) -> HeteroData:
    """Build one CPU PyG view from verified portable arrays and shared topology."""
    import torch
    from torch_geometric.data import HeteroData

    if matrix.dtype != np.float32 or matrix.shape != (
        topology.transaction_id.numel(),
        feature_dimensions,
    ):
        raise EdgeConstructionError("Transaction matrix shape or dtype changed")
    graph = HeteroData()
    graph["txn"].x = torch.from_numpy(matrix)
    graph["txn"].num_nodes = topology.transaction_id.numel()
    graph["txn"].transaction_id = topology.transaction_id
    graph["txn"].transaction_dt = topology.transaction_dt
    for name, indices in topology.entity_indices.items():
        graph[name].num_nodes = indices.numel()
        graph[name].node_index = indices
    for edge_type in architecture.edge_types:
        graph[edge_type].edge_index = topology.edge_indices[edge_type]
        graph[edge_type].edge_time = topology.edge_times[edge_type]
    graph.graph_scope = "full_training_structure_only"
    graph.temporal_rule = "strictly_earlier_per_seed_at_every_hop"
    validate_heterodata(graph, architecture, topology, feature_dimensions)
    return graph


def validate_heterodata(
    graph: HeteroData,
    architecture: GraphArchitecture,
    topology: GraphTopology,
    feature_dimensions: int,
) -> None:
    """Check PyG type keys, long indices, bounds, labels and temporal metadata."""
    import torch

    if (
        set(graph.node_types) != set(architecture.node_types)
        or set(graph.edge_types) != set(architecture.edge_types)
        or graph.graph_scope != "full_training_structure_only"
        or graph.temporal_rule != "strictly_earlier_per_seed_at_every_hop"
    ):
        raise EdgeConstructionError("HeteroData type or temporal scope changed")
    txn = graph["txn"]
    if (
        txn.x.dtype != torch.float32
        or txn.x.shape != (topology.transaction_id.numel(), feature_dimensions)
        or txn.num_nodes != topology.transaction_id.numel()
        or txn.transaction_id.dtype != torch.long
        or txn.transaction_dt.dtype != torch.long
        or "y" in txn
        or "isFraud" in txn
        or not torch.equal(txn.transaction_dt, topology.transaction_dt)
        or not torch.equal(txn.transaction_id, topology.transaction_id)
    ):
        raise EdgeConstructionError(
            "Transaction feature, alignment or label contract changed"
        )
    for name, indices in topology.entity_indices.items():
        store = graph[name]
        if (
            store.num_nodes != indices.numel()
            or store.node_index.dtype != torch.long
            or not torch.equal(store.node_index, indices)
        ):
            raise EdgeConstructionError(f"{name}: entity index contract changed")
    for entity in architecture.entities:
        name = entity.node_type
        forward_type = ("txn", f"has_{name}", name)
        reverse_type = (name, f"rev_has_{name}", "txn")
        forward = graph[forward_type].edge_index
        reverse = graph[reverse_type].edge_index
        if (
            forward.dtype != torch.long
            or reverse.dtype != torch.long
            or forward.ndim != 2
            or forward.shape[0] != 2
            or reverse.shape != forward.shape
            or not torch.equal(reverse, forward.flip(0))
            or not torch.equal(forward, topology.edge_indices[forward_type])
            or not torch.equal(reverse, topology.edge_indices[reverse_type])
            or (forward.shape[1] > 1 and torch.any(forward[0, 1:] <= forward[0, :-1]))
            or (
                forward.numel()
                and (
                    forward[0].max() >= txn.num_nodes
                    or forward[1].max() >= graph[name].num_nodes
                )
            )
            or (forward.numel() and (forward.min() < 0))
            or not torch.equal(
                graph[forward_type].edge_time, txn.transaction_dt[forward[0]]
            )
            or graph[forward_type].edge_time.dtype != torch.long
            or graph[reverse_type].edge_time.dtype != torch.long
            or not torch.equal(
                graph[reverse_type].edge_time, graph[forward_type].edge_time
            )
        ):
            raise EdgeConstructionError(f"{name}: edge bounds, reverse or time changed")


def build_graph_views(root: Path) -> tuple[dict[str, HeteroData], torch.Tensor]:
    """Return two feature views sharing topology, with labels outside both graphs."""
    topology = load_graph_topology(root)
    views = {
        variant: assemble_heterodata(root, topology, variant)
        for variant in ("initial", "expanded")
    }
    return views, topology.labels
