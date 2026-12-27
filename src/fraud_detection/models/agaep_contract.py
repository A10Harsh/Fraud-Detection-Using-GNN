"""Validate the Phase 8A contract and Phase 8B score temperature."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from fraud_detection.errors import DataValidationError
from fraud_detection.features.contracts import read_unique_yaml
from fraud_detection.graph.architecture import (
    GraphArchitecture,
    load_graph_architecture,
)
from fraud_detection.models.hgnn import HGNNConfig, load_hgnn_config


class AGAEPContractError(DataValidationError):
    """Raised when the proposed adversarial graph contract changes unexpectedly."""


@dataclass(frozen=True)
class AGAEPConfig:
    """Validated proposal with deliberately unresolved training controls."""

    hidden_dim: int
    score_temperature: float
    feature_dimensions: tuple[int, int]
    relation_count: int
    max_removed_fraction: float | None
    adversarial_weight: float | None
    budget_penalty_weight: float | None
    generator_steps_per_batch: int | None


def _section(raw: dict[str, object], name: str, keys: set[str]) -> dict[str, object]:
    value = raw.get(name)
    if not isinstance(value, dict) or set(value) != keys:
        raise AGAEPContractError(f"{name}: configuration keys changed")
    return value


def _fixed_section(
    raw: dict[str, object],
    name: str,
    fixed: dict[str, object],
    variable: set[str] | None = None,
) -> dict[str, object]:
    """Enforce a proposed policy while permitting declared experimental controls."""
    section = _section(raw, name, set(fixed) | (variable or set()))
    if any(section[key] != expected for key, expected in fixed.items()):
        raise AGAEPContractError(f"{name}: proposed policy changed")
    return section


def _optional_nonnegative(
    value: object, name: str, *, upper: float | None = None
) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AGAEPContractError(
            f"{name}: expected a nonnegative finite number or null"
        )
    number = float(value)
    if not isfinite(number) or number < 0 or (upper is not None and number > upper):
        raise AGAEPContractError(f"{name}: outside allowed range")
    return number


def validate_agaep_config(
    raw: object, architecture: GraphArchitecture, discriminator: HGNNConfig
) -> AGAEPConfig:
    """Check schema, typed graph invariants and compatibility with the existing HGNN."""
    if not isinstance(raw, dict) or set(raw) != {
        "version",
        "status",
        "discriminator",
        "generator",
        "attention",
        "perturbation",
        "objectives",
        "training",
    }:
        raise AGAEPContractError("AGAEP configuration keys changed")
    if (
        raw["version"] != 1
        or isinstance(raw["version"], bool)
        or raw["status"] != "proposed_untrained"
    ):
        raise AGAEPContractError("AGAEP must remain an untrained Phase 8A proposal")
    _fixed_section(
        raw,
        "discriminator",
        {
            "config": "configs/models/hgnn.yaml",
            "feature_dimensions": [6, 10],
            "reuse": "shared_hgnn_weights",
        },
    )
    gen = _fixed_section(
        raw,
        "generator",
        {
            "context": "available_prior_training_fraud_or_null",
            "historical_embeddings_detached": True,
            "empty_context": "learned_null",
        },
        {"hidden_dim", "score_temperature"},
    )
    _fixed_section(
        raw,
        "attention",
        {
            "scope": "present_forward_types",
            "reverse_policy": "tied",
            "normalization": "softmax",
            "score_inputs": ["seed_embedding", "relation_embedding", "fraud_context"],
        },
    )
    perturb = _fixed_section(
        raw,
        "perturbation",
        {
            "candidates": "existing_historical_edges",
            "current_seed_edges": "always_keep",
            "temporal_policy": "strictly_earlier",
            "mask": "straight_through_bernoulli",
            "reverse_policy": "tied",
        },
        {"max_removed_fraction"},
    )
    objectives = _fixed_section(
        raw,
        "objectives",
        {
            "supervised": "bce_with_logits",
            "generator": "maximize_perturbed_seed_loss_with_budget_penalty",
            "discriminator": "clean_plus_weighted_perturbed_seed_loss",
        },
        {"adversarial_weight", "budget_penalty_weight"},
    )
    training = _fixed_section(
        raw,
        "training",
        {
            "pretrain": "supervised_then_preserve_baseline_checkpoint",
            "adversarial": "alternating_generator_discriminator",
        },
        {"generator_steps_per_batch"},
    )
    if (
        gen["hidden_dim"] != discriminator.hidden_dim
        or isinstance(gen["hidden_dim"], bool)
        or gen["historical_embeddings_detached"] is not True
        or len(architecture.node_types) != 15
        or len(architecture.edge_types) != 28
        or sum(relation[0] == "txn" for relation in architecture.edge_types) != 14
    ):
        raise AGAEPContractError("AGAEP architecture or graph compatibility changed")
    fraction = _optional_nonnegative(
        perturb["max_removed_fraction"], "max_removed_fraction", upper=1
    )
    temperature = _optional_nonnegative(gen["score_temperature"], "score_temperature")
    if temperature is None or temperature <= 0:
        raise AGAEPContractError("score_temperature must be positive")
    adversarial_weight = _optional_nonnegative(
        objectives["adversarial_weight"], "adversarial_weight"
    )
    budget_weight = _optional_nonnegative(
        objectives["budget_penalty_weight"], "budget_penalty_weight"
    )
    steps = training["generator_steps_per_batch"]
    if steps is not None and (
        isinstance(steps, bool) or not isinstance(steps, int) or steps < 1
    ):
        raise AGAEPContractError(
            "generator_steps_per_batch: expected positive integer or null"
        )
    return AGAEPConfig(
        discriminator.hidden_dim,
        temperature,
        (6, 10),
        28,
        fraction,
        adversarial_weight,
        budget_weight,
        steps,
    )


def load_agaep_config(root: Path) -> AGAEPConfig:
    """Load the proposal against the repository's graph and HGNN contracts."""
    return validate_agaep_config(
        read_unique_yaml(root / "configs/models/agaep_hgnn.yaml"),
        load_graph_architecture(root),
        load_hgnn_config(root),
    )
