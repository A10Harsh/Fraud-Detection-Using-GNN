"""Experimental seed-local heterogeneous GraphSAGE fraud architecture."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import HeteroConv, SAGEConv

from fraud_detection.errors import DataValidationError
from fraud_detection.features.contracts import read_unique_yaml
from fraud_detection.graph.architecture import EdgeType, GraphArchitecture
from fraud_detection.graph.temporal import TemporalNeighborhood

if TYPE_CHECKING:
    from collections.abc import Mapping


class HGNNContractError(DataValidationError):
    """Raised when a model configuration or seed-local graph violates its contract."""


@dataclass(frozen=True)
class HGNNConfig:
    """Provisional two-layer architecture settings, independent of training."""

    hidden_dim: int
    layers: int
    neighbor_aggregation: str
    relation_aggregation: str
    activation: str
    normalization: str
    residual: bool
    dropout: float


@dataclass(frozen=True)
class HGNNOutput:
    """Raw seed logits and all local transaction embeddings for later reuse."""

    logits: torch.Tensor
    transaction_embeddings: torch.Tensor


def validate_hgnn_config(raw: object) -> HGNNConfig:
    """Validate an untrained proposal while permitting controlled dimension changes."""
    keys = {
        "version",
        "status",
        "hidden_dim",
        "layers",
        "neighbor_aggregation",
        "relation_aggregation",
        "activation",
        "normalization",
        "residual",
        "dropout",
    }
    if not isinstance(raw, dict) or set(raw) != keys:
        raise HGNNContractError("HGNN configuration keys changed")
    if raw["version"] != 1 or raw["status"] != "experimental_untrained":
        raise HGNNContractError("HGNN configuration must remain an untrained proposal")
    if (
        not isinstance(raw["hidden_dim"], int)
        or isinstance(raw["hidden_dim"], bool)
        or raw["hidden_dim"] <= 0
        or not isinstance(raw["layers"], int)
        or isinstance(raw["layers"], bool)
        or raw["layers"] <= 0
        or raw["neighbor_aggregation"] != "mean"
        or raw["relation_aggregation"] not in {"mean", "sum"}
        or raw["activation"] != "elu"
        or raw["normalization"] != "layernorm"
        or raw["residual"] is not True
        or not isinstance(raw["dropout"], (int, float))
        or isinstance(raw["dropout"], bool)
        or not 0 <= raw["dropout"] < 1
    ):
        raise HGNNContractError("HGNN dimensions, aggregation or layer policy changed")
    return HGNNConfig(
        raw["hidden_dim"],
        raw["layers"],
        raw["neighbor_aggregation"],
        raw["relation_aggregation"],
        raw["activation"],
        raw["normalization"],
        raw["residual"],
        float(raw["dropout"]),
    )


def load_hgnn_config(root: Path) -> HGNNConfig:
    """Load the experimental architecture with the repository YAML validator."""
    return validate_hgnn_config(read_unique_yaml(root / "configs/models/hgnn.yaml"))


def build_seed_graph(
    neighborhood: TemporalNeighborhood,
    transaction_features: torch.Tensor,
    architecture: GraphArchitecture,
) -> HeteroData:
    """Convert one Phase 7A local view to inputs with no labels, IDs or time scalars."""
    neighborhood.validate()
    if (
        set(neighborhood.entity_indices) != set(architecture.node_types) - {"txn"}
        or set(neighborhood.edge_indices) != set(architecture.edge_types)
        or transaction_features.ndim != 2
        or transaction_features.shape[0] != neighborhood.transaction_references.size
        or transaction_features.shape[1] not in {6, 10}
        or transaction_features.dtype != torch.float32
        or not torch.isfinite(transaction_features).all()
    ):
        raise HGNNContractError("Seed-local features or graph types changed")
    graph = HeteroData()
    graph["txn"].x = transaction_features
    graph["txn"].num_nodes = transaction_features.shape[0]
    for name, indices in neighborhood.entity_indices.items():
        graph[name].node_index = torch.from_numpy(
            indices.astype(np.int64, copy=False)
        ).to(transaction_features.device)
        graph[name].num_nodes = indices.size
    for relation, edge_index in neighborhood.edge_indices.items():
        graph[relation].edge_index = torch.from_numpy(edge_index).to(
            transaction_features.device
        )
    graph.graph_scope = "seed_local_temporal_only"
    return graph


def validate_hgnn_input(
    graph: HeteroData,
    architecture: GraphArchitecture,
    entity_counts: Mapping[str, int],
    feature_dim: int,
) -> None:
    """Reject full-graph use, feature leakage and malformed local typed indices."""
    scope = graph.graph_scope
    batched = (
        isinstance(scope, list)
        and bool(scope)
        and all(item == "seed_local_temporal_only" for item in scope)
    )
    if (
        scope != "seed_local_temporal_only"
        and not batched
        or batched
        and len(scope) != graph.num_graphs
        or set(graph.node_types) != set(architecture.node_types)
        or set(graph.edge_types) != set(architecture.edge_types)
        or set(entity_counts) != set(architecture.node_types) - {"txn"}
    ):
        raise HGNNContractError("HGNN requires the complete seed-local typed schema")
    transaction = graph["txn"]
    transaction_keys = (
        {"x", "num_nodes", "batch", "ptr"} if batched else {"x", "num_nodes"}
    )
    if (
        set(transaction.keys()) != transaction_keys
        or transaction.x.dtype != torch.float32
        or transaction.x.ndim != 2
        or transaction.x.shape != (transaction.num_nodes, feature_dim)
        or transaction.num_nodes < 1
        or not torch.isfinite(transaction.x).all()
    ):
        raise HGNNContractError("Transaction inputs must contain only finite features")
    if batched and (
        transaction.ptr.shape != (graph.num_graphs + 1,)
        or transaction.ptr[0] != 0
        or transaction.ptr[-1] != transaction.num_nodes
        or torch.any(transaction.ptr[1:] <= transaction.ptr[:-1])
        or transaction.batch.shape != (transaction.num_nodes,)
        or not torch.equal(
            transaction.batch,
            torch.repeat_interleave(
                torch.arange(graph.num_graphs, device=transaction.batch.device),
                transaction.ptr[1:] - transaction.ptr[:-1],
            ),
        )
    ):
        raise HGNNContractError("Batch transaction components changed")
    for entity in architecture.entities:
        name = entity.node_type
        store = graph[name]
        indices = store.node_index
        entity_keys = (
            {"node_index", "num_nodes", "batch", "ptr"}
            if batched
            else {"node_index", "num_nodes"}
        )
        if (
            set(store.keys()) != entity_keys
            or indices.dtype != torch.long
            or indices.ndim != 1
            or indices.numel() != store.num_nodes
            or (
                indices.numel()
                and (indices.min() < 0 or indices.max() >= entity_counts[name])
            )
        ):
            raise HGNNContractError(f"{name}: global entity embedding indices changed")
        if batched and (
            store.ptr.shape != (graph.num_graphs + 1,)
            or store.ptr[0] != 0
            or store.ptr[-1] != store.num_nodes
            or torch.any(store.ptr[1:] < store.ptr[:-1])
            or store.batch.shape != (store.num_nodes,)
            or not torch.equal(
                store.batch,
                torch.repeat_interleave(
                    torch.arange(graph.num_graphs, device=store.batch.device),
                    store.ptr[1:] - store.ptr[:-1],
                ),
            )
        ):
            raise HGNNContractError(f"{name}: batch component indices changed")
        forward = graph[("txn", f"has_{name}", name)].edge_index
        reverse = graph[(name, f"rev_has_{name}", "txn")].edge_index
        if (
            forward.dtype != torch.long
            or forward.ndim != 2
            or forward.shape[0] != 2
            or reverse.dtype != torch.long
            or reverse.shape != forward.shape
            or not torch.equal(reverse, forward.flip(0))
            or (
                forward.numel()
                and (
                    forward.min() < 0
                    or forward[0].max() >= transaction.num_nodes
                    or forward[1].max() >= store.num_nodes
                )
            )
        ):
            raise HGNNContractError(
                f"{name}: local edge bounds or reverse relation changed"
            )
        if (
            batched
            and forward.numel()
            and not torch.equal(transaction.batch[forward[0]], store.batch[forward[1]])
        ):
            raise HGNNContractError(f"{name}: cross-seed message-passing edge")


def _aggregate_relations(
    convolution: HeteroConv,
    features: dict[str, torch.Tensor],
    edges: dict[EdgeType, torch.Tensor],
    graph: HeteroData,
    aggregation: str,
    edge_weights: Mapping[EdgeType, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Reduce stacked PyG relation outputs within each independent seed component."""
    if edge_weights is None:
        outputs = convolution(features, edges) if edges else {}
    else:
        by_destination: dict[str, list[torch.Tensor]] = {}
        for relation, operator in convolution.convs.items():
            if relation not in edges:
                continue
            source, _, destination = relation
            message = _weighted_sage(
                operator,
                features[source],
                features[destination],
                edges[relation],
                edge_weights[relation],
            )
            by_destination.setdefault(destination, []).append(message)
        outputs = {
            destination: torch.stack(messages, dim=1)
            for destination, messages in by_destination.items()
        }
    messages = {}
    for name, values in outputs.items():
        if not isinstance(graph.graph_scope, list):
            messages[name] = (
                values.mean(dim=1) if aggregation == "mean" else values.sum(dim=1)
            )
            continue
        relations = [
            relation
            for relation, _ in convolution.convs.items()
            if relation in edges and relation[2] == name
        ]
        activity_by_relation = []
        for relation in relations:
            source_components = graph[relation[0]].batch[edges[relation][0]]
            activity = torch.zeros(
                graph.num_graphs, dtype=torch.bool, device=source_components.device
            )
            activity[source_components] = True
            activity_by_relation.append(activity[graph[name].batch])
        mask = torch.stack(activity_by_relation, dim=1)
        summed = (values * mask.unsqueeze(-1)).sum(dim=1)
        messages[name] = (
            summed / mask.sum(dim=1).clamp_min(1).unsqueeze(-1)
            if aggregation == "mean"
            else summed
        )
    return messages


def _weighted_sage(
    operator: SAGEConv,
    source_states: torch.Tensor,
    destination_states: torch.Tensor,
    edge_index: torch.Tensor,
    edge_weights: torch.Tensor,
) -> torch.Tensor:
    """Match SAGEConv's mean/root transforms with a differentiable weighted mean."""
    if operator.project and hasattr(operator, "lin"):
        source_states = operator.lin(source_states).relu()
    source, destination = edge_index
    weighted = source_states[source] * edge_weights.unsqueeze(-1)
    sums = source_states.new_zeros(
        (destination_states.shape[0], source_states.shape[1])
    )
    sums = sums.index_add(0, destination, weighted)
    denominators = source_states.new_zeros(destination_states.shape[0])
    denominators = denominators.index_add(0, destination, edge_weights)
    means = sums / denominators.clamp_min(torch.finfo(sums.dtype).eps).unsqueeze(-1)
    output = operator.lin_l(means)
    if operator.root_weight:
        output = output + operator.lin_r(destination_states)
    if operator.normalize:
        output = F.normalize(output, p=2.0, dim=-1)
    return output


def validate_hgnn_edge_weights(
    graph: HeteroData,
    architecture: GraphArchitecture,
    edge_weights: Mapping[EdgeType, torch.Tensor],
) -> None:
    """Reject malformed, asymmetric or seed-removing weighted graph inputs."""
    if set(edge_weights) != set(architecture.edge_types):
        raise HGNNContractError("Weighted graph requires all 28 typed relations")
    for entity in architecture.entities:
        name = entity.node_type
        forward_type = ("txn", f"has_{name}", name)
        reverse_type = (name, f"rev_has_{name}", "txn")
        forward = graph[forward_type].edge_index
        weights = edge_weights[forward_type]
        if (
            weights.ndim != 1
            or weights.shape[0] != forward.shape[1]
            or weights.dtype != graph["txn"].x.dtype
            or weights.device != forward.device
            or edge_weights[reverse_type] is not weights
            or not torch.isfinite(weights).all()
            or torch.any((weights < 0) | (weights > 1))
        ):
            raise HGNNContractError(f"{name}: invalid or unpaired edge weights")
        if forward.shape[1]:
            components = (
                graph["txn"].batch[forward[0]]
                if isinstance(graph.graph_scope, list)
                else torch.zeros_like(forward[0])
            )
            seeds = (
                graph["txn"].ptr[:-1]
                if isinstance(graph.graph_scope, list)
                else torch.zeros(1, dtype=torch.long, device=forward.device)
            )
            if torch.any(weights[forward[0] == seeds[components]] != 1):
                raise HGNNContractError(f"{name}: current seed association was removed")


class HGNN(nn.Module):
    """Two-layer typed GraphSAGE with independent entity embeddings and seed logits."""

    def __init__(
        self,
        architecture: GraphArchitecture,
        entity_counts: Mapping[str, int],
        transaction_feature_dim: int,
        config: HGNNConfig,
    ) -> None:
        super().__init__()
        if transaction_feature_dim not in {6, 10}:
            raise HGNNContractError("Transaction inputs must have six or ten features")
        if set(entity_counts) != set(architecture.node_types) - {"txn"} or any(
            count < 0 for count in entity_counts.values()
        ):
            raise HGNNContractError("HGNN needs all 14 nonnegative typed cardinalities")
        self.architecture = architecture
        self.entity_counts = dict(entity_counts)
        self.feature_dim = transaction_feature_dim
        self.config = config
        hidden = config.hidden_dim
        self.transaction_projection = nn.Linear(transaction_feature_dim, hidden)
        self.entity_embeddings = nn.ModuleDict(
            {name: nn.Embedding(count, hidden) for name, count in entity_counts.items()}
        )
        self.convolutions = nn.ModuleList(
            [
                HeteroConv(
                    {
                        relation: SAGEConv(
                            (hidden, hidden), hidden, aggr=config.neighbor_aggregation
                        )
                        for relation in architecture.edge_types
                    },
                    # Stack relation outputs so batched views can mask relations
                    # absent from one component before the configured reduction.
                    aggr=None,
                )
                for _ in range(config.layers)
            ]
        )
        self.normalizations = nn.ModuleList(
            [
                nn.ModuleDict(
                    {name: nn.LayerNorm(hidden) for name in architecture.node_types}
                )
                for _ in range(config.layers)
            ]
        )
        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(hidden, 1)

    def forward(
        self,
        graph: HeteroData,
        seed_indices: torch.Tensor | None = None,
        *,
        edge_weights: Mapping[EdgeType, torch.Tensor] | None = None,
    ) -> HGNNOutput:
        """Return raw logits for designated seeds and all local transaction states."""
        validate_hgnn_input(
            graph, self.architecture, self.entity_counts, self.feature_dim
        )
        if edge_weights is not None:
            validate_hgnn_edge_weights(graph, self.architecture, edge_weights)
        x_dict = {"txn": self.transaction_projection(graph["txn"].x)}
        for name, embedding in self.entity_embeddings.items():
            x_dict[name] = embedding(graph[name].node_index)
        # Empty relations are omitted so they cannot dilute active relation means.
        active_edges = {
            relation: edge_index
            for relation, edge_index in graph.edge_index_dict.items()
            if edge_index.shape[1] > 0
        }
        for convolution, normalizations in zip(
            self.convolutions, self.normalizations, strict=True
        ):
            messages = _aggregate_relations(
                convolution,
                x_dict,
                active_edges,
                graph,
                self.config.relation_aggregation,
                edge_weights,
            )
            x_dict = {
                name: self.dropout(
                    F.elu(
                        normalizations[name](
                            features + messages.get(name, torch.zeros_like(features))
                        )
                    )
                )
                for name, features in x_dict.items()
            }
        if seed_indices is None:
            seed_indices = torch.zeros(1, dtype=torch.long, device=x_dict["txn"].device)
        if (
            seed_indices.dtype != torch.long
            or seed_indices.ndim != 1
            or seed_indices.numel() == 0
            or seed_indices.min() < 0
            or seed_indices.max() >= x_dict["txn"].shape[0]
        ):
            raise HGNNContractError("Seed indices must name local transaction rows")
        logits = self.classifier(x_dict["txn"][seed_indices]).squeeze(-1)
        return HGNNOutput(logits, x_dict["txn"])
