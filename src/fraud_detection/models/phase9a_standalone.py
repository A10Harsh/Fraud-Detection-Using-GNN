"""Inference for the verified standalone Kaggle HGNN checkpoint contract.

This architecture is intentionally separate from the PyG production HGNN. Its
relation updates and feature transforms differ, so its weights are not portable.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

FEATURES = (
    "amount_log1p",
    "identity_available_float",
    "c1_robust",
    "d1_robust",
    "v13_robust",
    "product_c_indicator",
    "v13_missing_flag",
    "device_mobile_indicator",
    "txn_velocity_prior",
    "card1_reuse_prior",
)
ENTITIES = (
    "card1",
    "card2",
    "card3",
    "card4",
    "card5",
    "card6",
    "addr1",
    "addr2",
    "p_email",
    "r_email",
    "device",
    "devtype",
    "os",
    "browser",
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class StandaloneData:
    """Frozen train and validation arrays; entity IDs are typed, with -1 absent."""

    manifest: dict
    manifest_hash: str
    features: np.ndarray
    transaction_ids: np.ndarray
    offsets: np.ndarray
    entity_ids: np.ndarray
    train_labels: np.ndarray
    validation_labels: np.ndarray
    ptr: tuple[np.ndarray, ...]
    rows: tuple[np.ndarray, ...]
    row_times: tuple[np.ndarray, ...]

    @property
    def train_rows(self) -> int:
        return len(self.train_labels)

    @property
    def validation_rows(self) -> int:
        return len(self.validation_labels)


def _load_npz(data: bytes) -> dict[str, np.ndarray]:
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def load_data(path: Path) -> StandaloneData:
    """Verify the five-member archive before admitting any array to inference."""
    with zipfile.ZipFile(path) as archive:
        required = {
            "manifest.json",
            "transactions.npz",
            "labels.npz",
            "temporal_index.npz",
            "vocabularies.json",
        }
        if set(archive.namelist()) != required or archive.testzip() is not None:
            raise ValueError("Standalone preprocessing ZIP members or CRC are invalid")
        payloads = {name: archive.read(name) for name in required}
    manifest = json.loads(payloads["manifest.json"])
    if (
        manifest.get("schema") != "standalone_v1"
        or tuple(manifest.get("features", ())) != FEATURES
        or tuple(manifest.get("entities", {})) != ENTITIES
        or manifest.get("missing_or_unseen_code") != -1
    ):
        raise ValueError("Standalone feature, entity or missing-value contract changed")
    for name in required - {"manifest.json"}:
        if sha256(payloads[name]) != manifest["sha256"].get(name):
            raise ValueError(f"Standalone payload checksum mismatch: {name}")
    arrays = _load_npz(payloads["transactions.npz"])
    labels = _load_npz(payloads["labels.npz"])
    index = _load_npz(payloads["temporal_index.npz"])
    vocabularies = json.loads(payloads["vocabularies.json"])
    a, v = manifest["train_rows"], manifest["validation_rows"]
    features, ids, offsets, entity_ids = (
        arrays[name] for name in ("X", "transaction_id", "offsets", "entity_ids")
    )
    if (
        features.shape != (a + v, len(FEATURES))
        or features.dtype != np.float32
        or ids.shape != (a + v,)
        or ids.dtype != np.int64
        or offsets.shape != ids.shape
        or offsets.dtype != np.int64
        or entity_ids.shape != (a + v, len(ENTITIES))
        or entity_ids.dtype != np.int32
        or labels["train"].shape != (a,)
        or labels["train"].dtype != np.int8
        or labels["validation"].shape != (v,)
        or labels["validation"].dtype != np.int8
        or not np.isfinite(features).all()
        or len(np.unique(ids)) != len(ids)
        or np.any(offsets[1:] < offsets[:-1])
        or offsets[a - 1] >= offsets[a]
        or not np.isin(labels["train"], [0, 1]).all()
        or not np.isin(labels["validation"], [0, 1]).all()
    ):
        raise ValueError("Standalone transaction arrays violate shape or chronology")
    ptr, rows, row_times = [], [], []
    for j, kind in enumerate(ENTITIES):
        count = manifest["entity_counts"][kind]
        codes = entity_ids[:, j]
        p, r = index[kind + "_ptr"], index[kind + "_rows"]
        if (
            len(vocabularies[kind]) != count
            or len(set(map(str, vocabularies[kind]))) != count
            or np.any((codes < -1) | (codes >= count))
            or not np.array_equal(
                np.unique(codes[:a][codes[:a] >= 0]), np.arange(count)
            )
            or p.shape != (count + 1,)
            or p.dtype != np.int64
            or r.dtype != np.int32
            or p[0] != 0
            or p[-1] != len(r)
            or np.any(p[1:] < p[:-1])
            or np.any((r < 0) | (r >= a + v))
            or not np.array_equal(codes[r], np.repeat(np.arange(count), np.diff(p)))
            or not np.array_equal(np.sort(r), np.flatnonzero(codes >= 0))
        ):
            raise ValueError(f"Standalone typed vocabulary or index invalid: {kind}")
        times = offsets[r]
        if any(
            np.any(times[p[i] + 1 : p[i + 1]] < times[p[i] : p[i + 1] - 1])
            for i in range(count)
        ):
            raise ValueError(f"Temporal index is not sorted: {kind}")
        ptr.append(p)
        rows.append(r)
        row_times.append(times)
    return StandaloneData(
        manifest,
        sha256(payloads["manifest.json"]),
        features,
        ids,
        offsets,
        entity_ids,
        labels["train"],
        labels["validation"],
        tuple(ptr),
        tuple(rows),
        tuple(row_times),
    )


Batch = tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], list[torch.Tensor]]


def make_batch(
    data: StandaloneData, seeds: np.ndarray, rng: np.random.Generator, fanout: int = 5
) -> Batch:
    """Build disconnected seed views with strictly earlier, typed associations."""
    if fanout < 0 or np.any((seeds < 0) | (seeds >= len(data.offsets))):
        raise ValueError("Invalid fanout or transaction seed")
    tx: list[int] = []
    seed_positions: list[int] = []
    entity_ids: list[list[int]] = [[] for _ in ENTITIES]
    edges: list[list[tuple[int, int, int, int]]] = [[] for _ in ENTITIES]
    for component, seed_value in enumerate(seeds):
        seed = int(seed_value)
        local = {seed: len(tx)}
        seed_positions.append(len(tx))
        tx.append(seed)
        for j in range(len(ENTITIES)):
            entity = int(data.entity_ids[seed, j])
            if entity < 0:
                continue
            local_entity = len(entity_ids[j])
            entity_ids[j].append(entity)
            edges[j].append((local[seed], local_entity, component, 0))
            lo, hi = data.ptr[j][entity : entity + 2]
            # Left cutoff excludes simultaneous observations at every relation.
            end = lo + np.searchsorted(
                data.row_times[j][lo:hi], data.offsets[seed], side="left"
            )
            available = int(end - lo)
            if available == 0:
                continue
            chosen = data.rows[j][
                lo + rng.choice(available, min(fanout, available), replace=False)
            ]
            for row_value in chosen:
                row = int(row_value)
                if row not in local:
                    local[row] = len(tx)
                    tx.append(row)
                edges[j].append((local[row], local_entity, component, 1))
    return (
        torch.as_tensor(data.features[tx], dtype=torch.float32),
        torch.as_tensor(seed_positions),
        [torch.as_tensor(values, dtype=torch.long) for values in entity_ids],
        [torch.as_tensor(values, dtype=torch.long).reshape(-1, 4) for values in edges],
    )


def _mean_messages(
    source: torch.Tensor, index: torch.Tensor, weights: torch.Tensor, count: int
) -> tuple[torch.Tensor, torch.Tensor]:
    out = source.new_zeros((count, source.shape[1])).index_add(
        0, index, source * weights[:, None]
    )
    den = weights.new_zeros(count).index_add(0, index, weights)
    return out / den.clamp_min(1)[:, None], den


class StandaloneLayer(nn.Module):
    """Exact clean-path relation update used by the Kaggle notebook."""

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.to_e = nn.ModuleList(nn.Linear(hidden, hidden) for _ in ENTITIES)
        self.to_t = nn.ModuleList(nn.Linear(hidden, hidden) for _ in ENTITIES)
        self.nt = nn.LayerNorm(hidden)
        self.ne = nn.ModuleList(nn.LayerNorm(hidden) for _ in ENTITIES)

    def forward(
        self,
        transactions: torch.Tensor,
        entities: list[torch.Tensor],
        edges: list[torch.Tensor],
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        total = torch.zeros_like(transactions)
        present = transactions.new_zeros(len(transactions))
        updated = []
        for j, (entity, edge) in enumerate(zip(entities, edges, strict=True)):
            ti, ei = edge[:, 0], edge[:, 1]
            weights = transactions.new_ones(len(edge))
            em, _ = _mean_messages(transactions[ti], ei, weights, len(entity))
            tm, _ = _mean_messages(entity[ei], ti, weights, len(transactions))
            mask = (
                transactions.new_zeros(len(transactions))
                .index_add(0, ti, weights)
                .gt(0)
            )
            total = total + self.to_t[j](tm) * mask[:, None]
            present = present + mask
            updated.append(
                F.dropout(
                    F.elu(self.ne[j](entity + self.to_e[j](em))), 0.2, self.training
                )
            )
        transactions = F.dropout(
            F.elu(self.nt(transactions + total / present.clamp_min(1)[:, None])),
            0.2,
            self.training,
        )
        return transactions, updated


class StandaloneHGNN(nn.Module):
    """Standalone ten-feature discriminator; no label, ID or offset input."""

    def __init__(self, counts: list[int], hidden: int = 64) -> None:
        super().__init__()
        self.proj = nn.Linear(10, hidden)
        self.emb = nn.ModuleList(nn.Embedding(count, hidden) for count in counts)
        self.layers = nn.ModuleList([StandaloneLayer(hidden), StandaloneLayer(hidden)])
        self.head = nn.Linear(hidden, 1)

    def forward(self, batch: Batch) -> torch.Tensor:
        features, seeds, ids, edges = batch
        transactions = self.proj(features)
        entities = [
            embedding(indices) for embedding, indices in zip(self.emb, ids, strict=True)
        ]
        for layer in self.layers:
            transactions, entities = layer(transactions, entities, edges)
        return self.head(transactions[seeds]).squeeze(-1)


class StandaloneGenerator(nn.Module):
    """Load generator weights strictly; clean inference omits this module."""

    def __init__(self, hidden: int = 64) -> None:
        super().__init__()
        self.rel = nn.Linear(hidden, len(ENTITIES))
        self.score = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.ELU(), nn.Linear(hidden, 1)
        )
