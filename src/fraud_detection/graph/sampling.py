"""Bounded, seed-specific temporal sampling over typed entity CSR ranges."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np

from fraud_detection.features.contracts import read_unique_yaml
from fraud_detection.graph.architecture import load_graph_architecture
from fraud_detection.graph.temporal import (
    TemporalGraphError,
    TemporalGraphIndex,
    TemporalNeighborhood,
)
from fraud_detection.graph.temporal_replay import (
    TemporalValidationReplay,
    ValidationSeed,
)


@dataclass(frozen=True)
class SamplingProfile:
    """A proposed per-entity fanout map and reproducible random seed."""

    name: str
    fanouts: Mapping[str, int]
    random_seed: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "fanouts", MappingProxyType(dict(self.fanouts)))


@dataclass(frozen=True)
class SampledExpansion:
    """One entity expansion and its eligible versus selected transaction counts."""

    round_index: int
    entity_type: str
    entity_index: int
    eligible_count: int
    selected_references: np.ndarray


@dataclass(frozen=True)
class SampledNeighborhood:
    """One independent PyG-ready local graph plus auditable sampling decisions."""

    graph: TemporalNeighborhood
    expansions: tuple[SampledExpansion, ...]
    profile: SamplingProfile

    @property
    def selected_walks(self) -> int:
        return sum(item.selected_references.size for item in self.expansions)


def validate_sampling_config(
    raw: object, entity_types: set[str]
) -> dict[str, SamplingProfile]:
    """Resolve three unselected proposals and optional typed relation overrides."""
    if (
        not isinstance(raw, dict)
        or set(raw) != {"version", "status", "random_seed", "profiles"}
        or raw["version"] != 1
        or raw["status"] != "proposed_unselected"
        or not isinstance(raw["random_seed"], int)
        or isinstance(raw["random_seed"], bool)
        or raw["random_seed"] < 0
        or not isinstance(raw["profiles"], dict)
        or set(raw["profiles"]) != {"fanout_5", "fanout_10", "fanout_20"}
    ):
        raise TemporalGraphError(
            "Sampling config must contain three unselected profiles"
        )
    profiles = {}
    for name, expected_default in (
        ("fanout_5", 5),
        ("fanout_10", 10),
        ("fanout_20", 20),
    ):
        item = raw["profiles"][name]
        if (
            not isinstance(item, dict)
            or set(item) != {"default", "per_relation"}
            or item["default"] != expected_default
            or not isinstance(item["per_relation"], dict)
            or not set(item["per_relation"]) <= entity_types
            or any(
                not isinstance(value, int) or isinstance(value, bool) or value <= 0
                for value in item["per_relation"].values()
            )
        ):
            raise TemporalGraphError(
                f"{name}: invalid default or typed fanout override"
            )
        fanouts = {
            entity: item["per_relation"].get(entity, expected_default)
            for entity in sorted(entity_types)
        }
        profiles[name] = SamplingProfile(name, fanouts, raw["random_seed"])
    return profiles


def load_sampling_profiles(root: Path) -> dict[str, SamplingProfile]:
    """Load proposals while reusing the validated Phase 6A entity schema."""
    architecture = load_graph_architecture(root)
    raw = read_unique_yaml(root / "configs/hgnn/temporal_sampling.yaml")
    return validate_sampling_config(
        raw, {entity.node_type for entity in architecture.entities}
    )


def sample_positions(
    population: int, fanout: int, generator: np.random.Generator
) -> np.ndarray:
    """Uniformly draw unique range positions in O(fanout) memory (Floyd's method)."""
    if population < 0 or fanout <= 0:
        raise TemporalGraphError(
            "Population and fanout must be nonnegative and positive"
        )
    count = min(population, fanout)
    if count == population:
        return np.arange(population, dtype=np.int64)
    selected: set[int] = set()
    for upper in range(population - count, population):
        proposed = int(generator.integers(0, upper + 1))
        selected.add(upper if proposed in selected else proposed)
    return np.fromiter(sorted(selected), dtype=np.int64, count=count)


class TemporalNeighborSampler:
    """Sample each entity's eligible training/committed-validation range on demand."""

    def __init__(self, index: TemporalGraphIndex, profile: SamplingProfile) -> None:
        if (
            set(profile.fanouts) != set(index.entity_counts)
            or any(
                not isinstance(value, int) or isinstance(value, bool) or value <= 0
                for value in profile.fanouts.values()
            )
            or not isinstance(profile.random_seed, int)
            or isinstance(profile.random_seed, bool)
            or profile.random_seed < 0
        ):
            raise TemporalGraphError("Sampler fanouts must cover every typed entity")
        self.index = index
        self.profile = profile

    def _generator(
        self, seed_reference: int, round_index: int, name: str, entity_index: int
    ) -> np.random.Generator:
        key = (
            f"{self.profile.random_seed}:{seed_reference}:"
            f"{round_index}:{name}:{entity_index}"
        ).encode()
        digest = hashlib.blake2b(key, digest_size=16).digest()
        return np.random.default_rng(int.from_bytes(digest, "little"))

    def sample_training(self, reference: int, *, hops: int = 2) -> SampledNeighborhood:
        """Return an isolated local graph for one chronological training seed."""
        associations = self.index.training_associations(reference)
        return self._sample(
            reference, int(self.index.offsets[reference]), associations, hops
        )

    def sample_training_batch(
        self, references: tuple[int, ...], *, hops: int = 2
    ) -> tuple[SampledNeighborhood, ...]:
        """Sample seeds independently; their current states never become history."""
        return tuple(
            self.sample_training(reference, hops=hops) for reference in references
        )

    def sample_validation_batch(
        self,
        replay: TemporalValidationReplay,
        seeds: tuple[ValidationSeed, ...],
        *,
        hops: int = 2,
    ) -> tuple[SampledNeighborhood, ...]:
        """Sample tied validation seeds before a separate replay.commit_batch call."""
        if replay.index is not self.index:
            raise TemporalGraphError(
                "Validation replay uses a different training index"
            )
        ordered = replay._batch(seeds)
        return tuple(
            self._sample(seed.reference, seed.offset, seed.associations, hops, replay)
            for seed in ordered
        )

    def _sample(
        self,
        seed_reference: int,
        seed_offset: int,
        seed_associations: Mapping[str, int],
        hops: int,
        replay: TemporalValidationReplay | None = None,
    ) -> SampledNeighborhood:
        if hops < 2 or hops % 2:
            raise TemporalGraphError("Sampling hops must be an even integer >= 2")
        if set(seed_associations) - set(self.index.entity_counts):
            raise TemporalGraphError("Seed has an unknown typed entity relation")
        visited = {seed_reference}
        frontier = {seed_reference}
        expanded: set[tuple[str, int]] = set()
        expansions: list[SampledExpansion] = []
        eligible_walks = 0

        def associations_for(reference: int) -> Mapping[str, int]:
            if reference == seed_reference:
                return seed_associations
            if reference < self.index.training_count:
                return self.index.training_associations(reference)
            if replay is None:
                raise TemporalGraphError("Validation history requires replay state")
            return replay._committed_associations[reference]

        for round_index in range(hops // 2):
            next_frontier: set[int] = set()
            for reference in sorted(frontier):
                for name, entity_index in sorted(associations_for(reference).items()):
                    key = (name, entity_index)
                    if key in expanded:
                        continue
                    expanded.add(key)
                    adjacency = self.index.adjacency[name]
                    start, stop = adjacency.eligible_range(entity_index, seed_offset)
                    training_count = stop - start
                    validation_count = (
                        replay.prior_count(name, entity_index, seed_offset)
                        if replay is not None
                        else 0
                    )
                    population = training_count + validation_count
                    eligible_walks += population
                    positions = sample_positions(
                        population,
                        self.profile.fanouts[name],
                        self._generator(
                            seed_reference, round_index, name, entity_index
                        ),
                    )
                    training = adjacency.transactions[
                        start + positions[positions < training_count]
                    ]
                    validation = (
                        replay.take_prior_positions(
                            name,
                            entity_index,
                            positions[positions >= training_count] - training_count,
                        )
                        if replay is not None
                        else np.empty(0, dtype=np.int64)
                    )
                    chosen = np.sort(
                        np.concatenate((training, validation)).astype(np.int64)
                    )
                    expansions.append(
                        SampledExpansion(
                            round_index, name, entity_index, population, chosen
                        )
                    )
                    next_frontier.update(int(item) for item in chosen)
            next_frontier -= visited
            visited.update(next_frontier)
            frontier = next_frontier
            if not frontier:
                break

        history = sorted(visited - {seed_reference})
        references = np.array([seed_reference, *history], dtype=np.int64)
        times = np.array(
            [
                seed_offset,
                *(
                    int(self.index.offsets[ref])
                    if ref < self.index.training_count
                    else replay._committed_offsets[ref]
                    for ref in history
                ),
            ],
            dtype=np.int64,
        )
        # Materialization closes typed links among selected nodes only. The node set
        # stays bounded, but a future model must still validate layerwise message flow.
        graph = self.index._materialize(
            seed_reference,
            seed_offset,
            references,
            times,
            associations_for,
            eligible_walks,
        )
        return SampledNeighborhood(graph, tuple(expansions), self.profile)
