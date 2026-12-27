"""Phase 8B relation attention and eligible edge scores, without perturbation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Batch

from fraud_detection.graph.architecture import GraphArchitecture
from fraud_detection.graph.sampling import SampledNeighborhood
from fraud_detection.models.agaep_contract import AGAEPConfig, AGAEPContractError
from fraud_detection.models.hgnn import HGNN, HGNNContractError, validate_hgnn_input


@dataclass(frozen=True)
class GeneratorCandidates:
    """Candidate positions in forward edge arrays, aligned to disjoint components."""

    seed_indices: torch.Tensor  # [B], local transaction rows
    seed_references: tuple[int, ...]  # stable global references for RNG isolation
    seed_offsets: torch.Tensor  # raw int64 [B]
    transaction_offsets: torch.Tensor  # raw int64 [N], aligned with local rows
    relation_present: torch.Tensor  # bool [B, 14]
    edge_positions: dict[str, torch.Tensor]  # int64 [C_r]
    edge_components: dict[str, torch.Tensor]  # int64 [C_r]


@dataclass(frozen=True)
class GeneratorScores:
    """Attention and continuous keep scores; no edges are sampled or changed."""

    attention: torch.Tensor  # [B, 14], zero for absent forward types
    edge_logits: dict[str, torch.Tensor]  # [C_r]
    keep_probabilities: dict[str, torch.Tensor]  # [C_r]


def _validate_sample_slice(
    graph: Batch,
    sample: SampledNeighborhood,
    component: int,
    entity_name: str,
    edge_start: int,
) -> tuple[int, np.ndarray]:
    """Match local typed edges to PyG's concatenated edge order exactly."""
    local = sample.graph.edge_indices[("txn", f"has_{entity_name}", entity_name)]
    count = local.shape[1]
    expected = torch.as_tensor(local, device=graph["txn"].x.device).clone()
    expected[0] += graph["txn"].ptr[component]
    expected[1] += graph[entity_name].ptr[component]
    actual = graph[("txn", f"has_{entity_name}", entity_name)].edge_index
    if (
        not torch.equal(actual[:, edge_start : edge_start + count], expected)
        or np.count_nonzero(local[0] == 0) > 1
        or np.unique(local.T, axis=0).shape[0] != count
    ):
        raise AGAEPContractError(
            f"{entity_name}: sampled edges or current association changed"
        )
    # Local transaction zero is the current seed. Only strictly prior rows may
    # become perturbation candidates; the sampled neighborhood validates times.
    return count, np.flatnonzero(local[0] > 0).astype(np.int64)


def build_generator_candidates(
    graph: Batch,
    samples: Sequence[SampledNeighborhood],
    architecture: GraphArchitecture,
    entity_counts: Mapping[str, int],
    feature_dim: int,
) -> GeneratorCandidates:
    """Validate sampled temporal provenance and locate existing historical edges.

    `graph` is the Phase 7C feature-only Batch; `samples` must be the same ordered
    seed views used to build it. The returned indices never include seed edges.
    """
    if not isinstance(graph, Batch) or not samples or len(samples) != graph.num_graphs:
        raise AGAEPContractError("Candidates require matching sampled seed components")
    try:
        validate_hgnn_input(graph, architecture, entity_counts, feature_dim)
    except HGNNContractError as error:
        raise AGAEPContractError(str(error)) from error
    names = tuple(entity.node_type for entity in architecture.entities)
    device = graph["txn"].x.device
    presence = torch.zeros((len(samples), len(names)), dtype=torch.bool, device=device)
    positions: dict[str, list[torch.Tensor]] = {name: [] for name in names}
    components: dict[str, list[torch.Tensor]] = {name: [] for name in names}
    cursors = {name: 0 for name in names}
    offsets = []
    seed_references = []
    seed_offsets = []
    for component, sample in enumerate(samples):
        sample.graph.validate()
        local_count = sample.graph.transaction_references.size
        if graph["txn"].ptr[component + 1] - graph["txn"].ptr[component] != local_count:
            raise AGAEPContractError("Sampled transaction rows do not align with Batch")
        offsets.append(torch.as_tensor(sample.graph.transaction_offsets, device=device))
        seed_references.append(int(sample.graph.seed_reference))
        seed_offsets.append(int(sample.graph.seed_offset))
        for relation_index, name in enumerate(names):
            count, historical = _validate_sample_slice(
                graph, sample, component, name, cursors[name]
            )
            presence[component, relation_index] = count > 0
            if historical.size:
                positions[name].append(
                    torch.as_tensor(historical + cursors[name], device=device)
                )
                components[name].append(
                    torch.full(
                        (historical.size,), component, dtype=torch.long, device=device
                    )
                )
            cursors[name] += count
    edge_positions = {}
    edge_components = {}
    for name in names:
        total = graph[("txn", f"has_{name}", name)].edge_index.shape[1]
        if cursors[name] != total:
            raise AGAEPContractError(f"{name}: unpaired Batch edge tail")
        edge_positions[name] = (
            torch.cat(positions[name])
            if positions[name]
            else torch.empty(0, dtype=torch.long, device=device)
        )
        edge_components[name] = (
            torch.cat(components[name])
            if components[name]
            else torch.empty(0, dtype=torch.long, device=device)
        )
    if len(set(seed_references)) != len(seed_references):
        raise AGAEPContractError("Generator seed references must be unique")
    return GeneratorCandidates(
        graph["txn"].ptr[:-1].clone(),
        tuple(seed_references),
        torch.tensor(seed_offsets, dtype=torch.long, device=device),
        torch.cat(offsets).to(torch.long),
        presence,
        edge_positions,
        edge_components,
    )


def hgnn_entity_states(model: HGNN, graph: Batch) -> dict[str, torch.Tensor]:
    """Reuse the discriminator's typed embedding tables without graph labels."""
    return {
        name: embedding(graph[name].node_index)
        for name, embedding in model.entity_embeddings.items()
    }


class EdgeTypeAttentionGenerator(nn.Module):
    """Score present relation types and existing historical edges only."""

    def __init__(self, architecture: GraphArchitecture, config: AGAEPConfig) -> None:
        super().__init__()
        if len(architecture.entities) != 14 or config.relation_count != 28:
            raise AGAEPContractError("Generator requires the validated typed schema")
        self.names = tuple(entity.node_type for entity in architecture.entities)
        self.hidden_dim = config.hidden_dim
        self.temperature = config.score_temperature
        self.relation_embeddings = nn.Embedding(len(self.names), self.hidden_dim)
        self.null_context = nn.Parameter(torch.zeros(self.hidden_dim))
        self.attention_network = nn.Sequential(
            nn.Linear(3 * self.hidden_dim, self.hidden_dim),
            nn.ELU(),
            nn.Linear(self.hidden_dim, 1),
        )
        self.edge_network = nn.Sequential(
            nn.Linear(5 * self.hidden_dim + 1, self.hidden_dim),
            nn.ELU(),
            nn.Linear(self.hidden_dim, 1),
        )

    def forward(
        self,
        graph: Batch,
        candidates: GeneratorCandidates,
        transaction_states: torch.Tensor,
        entity_states: Mapping[str, torch.Tensor],
    ) -> GeneratorScores:
        """Return attention [B,14] and edge scores [C_r], with no mask sampling."""
        hidden = self.hidden_dim
        nodes = graph["txn"].num_nodes
        if (
            transaction_states.shape != (nodes, hidden)
            or not torch.isfinite(transaction_states).all()
            or candidates.relation_present.shape != (graph.num_graphs, 14)
            or candidates.relation_present.dtype != torch.bool
            or len(candidates.seed_references) != graph.num_graphs
            or candidates.seed_offsets.shape != (graph.num_graphs,)
            or candidates.transaction_offsets.shape != (nodes,)
            or graph["txn"].x.device != transaction_states.device
            or candidates.seed_indices.device != transaction_states.device
            or not torch.equal(candidates.seed_indices, graph["txn"].ptr[:-1])
            or set(entity_states) != set(self.names)
            or set(candidates.edge_positions) != set(self.names)
            or set(candidates.edge_components) != set(self.names)
        ):
            raise AGAEPContractError("Generator feature or candidate shapes changed")
        device = transaction_states.device
        if candidates.relation_present.device != device:
            raise AGAEPContractError(
                "Generator states and candidates must share device"
            )
        for name in self.names:
            states = entity_states[name]
            if (
                states.shape != (graph[name].num_nodes, hidden)
                or states.device != device
                or not torch.isfinite(states).all()
            ):
                raise AGAEPContractError(f"{name}: typed entity states changed")
        seeds = transaction_states[candidates.seed_indices]
        context = self.null_context.expand(graph.num_graphs, -1)
        relations = self.relation_embeddings.weight
        relation_inputs = torch.cat(
            (
                seeds[:, None, :].expand(-1, len(self.names), -1),
                relations[None, :, :].expand(graph.num_graphs, -1, -1),
                context[:, None, :].expand(-1, len(self.names), -1),
            ),
            dim=-1,
        )
        attention_logits = self.attention_network(relation_inputs).squeeze(-1)
        present = candidates.relation_present
        # A finite sentinel avoids NaNs for isolated seeds with no present types.
        attention = (
            F.softmax(
                attention_logits.masked_fill(
                    ~present, torch.finfo(attention_logits.dtype).min
                ),
                dim=-1,
            )
            * present
        )
        if not torch.isfinite(attention).all():
            raise AGAEPContractError("Relation attention became non-finite")
        logits: dict[str, torch.Tensor] = {}
        probabilities: dict[str, torch.Tensor] = {}
        for relation_index, name in enumerate(self.names):
            positions = candidates.edge_positions[name]
            component = candidates.edge_components[name]
            if (
                positions.numel() != component.numel()
                or positions.dtype != torch.long
                or component.dtype != torch.long
                or positions.device != device
                or component.device != device
            ):
                raise AGAEPContractError(f"{name}: candidate positions changed")
            forward = graph[("txn", f"has_{name}", name)].edge_index
            all_components = graph["txn"].batch[forward[0]]
            expected = torch.nonzero(
                forward[0] != candidates.seed_indices[all_components]
            ).flatten()
            if not torch.equal(positions, expected) or not torch.equal(
                component, all_components[expected]
            ):
                raise AGAEPContractError(f"{name}: invalid historical edge candidate")
            if positions.numel() == 0:
                logits[name] = transaction_states.new_empty(0)
                probabilities[name] = transaction_states.new_empty(0)
                continue
            transaction_rows, entity_rows = forward[:, positions]
            if (
                not torch.equal(graph["txn"].batch[transaction_rows], component)
                or not torch.equal(graph[name].batch[entity_rows], component)
                or torch.any(transaction_rows == candidates.seed_indices[component])
                or not torch.all(present[component, relation_index])
            ):
                raise AGAEPContractError(f"{name}: invalid historical edge candidate")
            edge_inputs = torch.cat(
                (
                    seeds[component],
                    transaction_states[transaction_rows],
                    entity_states[name][entity_rows],
                    relations[relation_index].expand(positions.numel(), -1),
                    context[component],
                    attention[component, relation_index, None],
                ),
                dim=-1,
            )
            edge_logits = self.edge_network(edge_inputs).squeeze(-1)
            if not torch.isfinite(edge_logits).all():
                raise AGAEPContractError(f"{name}: edge logits became non-finite")
            logits[name] = edge_logits
            probabilities[name] = torch.sigmoid(edge_logits / self.temperature)
        return GeneratorScores(attention, logits, probabilities)
