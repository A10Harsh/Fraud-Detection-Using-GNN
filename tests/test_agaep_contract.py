"""Focused synthetic checks for the Phase 8A architecture proposal."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from fraud_detection.features.contracts import read_unique_yaml
from fraud_detection.graph.architecture import load_graph_architecture
from fraud_detection.models.agaep_contract import (
    AGAEPContractError,
    load_agaep_config,
    validate_agaep_config,
)
from fraud_detection.models.hgnn import load_hgnn_config

ROOT = Path(__file__).resolve().parents[1]


def _proposal() -> dict[str, object]:
    return deepcopy(read_unique_yaml(ROOT / "configs/models/agaep_hgnn.yaml"))


def _validate(raw: object) -> None:
    validate_agaep_config(raw, load_graph_architecture(ROOT), load_hgnn_config(ROOT))


def test_default_proposal_reuses_graph_and_hgnn_contracts() -> None:
    config = load_agaep_config(ROOT)
    assert config.feature_dimensions == (6, 10)
    assert config.hidden_dim == 64
    assert config.score_temperature == 1.0
    assert config.relation_count == 28
    assert config.max_removed_fraction is None
    assert config.adversarial_weight is None
    assert config.generator_steps_per_batch is None


@pytest.mark.parametrize(
    ("section", "field", "invalid"),
    [
        ("discriminator", "config", "other.yaml"),
        ("discriminator", "feature_dimensions", [10]),
        ("generator", "context", "validation_fraud_labels"),
        ("generator", "historical_embeddings_detached", False),
        ("generator", "score_temperature", 0),
        ("generator", "score_temperature", float("nan")),
        ("generator", "score_temperature", True),
        ("attention", "reverse_policy", "independent"),
        ("attention", "scope", "all_including_missing"),
        ("perturbation", "candidates", "all_possible_edges"),
        ("perturbation", "current_seed_edges", "may_drop"),
        ("perturbation", "temporal_policy", "at_or_before"),
        ("perturbation", "reverse_policy", "independent"),
        ("perturbation", "max_removed_fraction", 1.1),
        ("perturbation", "max_removed_fraction", float("nan")),
        ("perturbation", "max_removed_fraction", float("-inf")),
        ("objectives", "adversarial_weight", -1),
        ("training", "generator_steps_per_batch", 0),
    ],
)
def test_rejects_leakage_or_incompatible_policy(
    section: str, field: str, invalid: object
) -> None:
    proposal = _proposal()
    proposal[section][field] = invalid
    with pytest.raises(AGAEPContractError):
        _validate(proposal)


def test_accepts_explicit_bounded_experimental_controls() -> None:
    proposal = _proposal()
    proposal["perturbation"]["max_removed_fraction"] = 0.2
    proposal["objectives"]["adversarial_weight"] = 0.5
    proposal["objectives"]["budget_penalty_weight"] = 1.0
    proposal["training"]["generator_steps_per_batch"] = 1
    config = validate_agaep_config(
        proposal, load_graph_architecture(ROOT), load_hgnn_config(ROOT)
    )
    assert config.max_removed_fraction == 0.2
    assert config.adversarial_weight == 0.5
    assert config.budget_penalty_weight == 1.0
    assert config.generator_steps_per_batch == 1


def test_rejects_extra_unreviewed_configuration() -> None:
    proposal = _proposal()
    proposal["perturbation"]["new_relation"] = True
    with pytest.raises(AGAEPContractError, match="perturbation"):
        _validate(proposal)
