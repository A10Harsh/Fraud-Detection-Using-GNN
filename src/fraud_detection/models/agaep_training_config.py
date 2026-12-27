"""Validated, unselected settings for bounded AGAEP-HGNN experiments."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from fraud_detection.features.contracts import read_unique_yaml
from fraud_detection.models.agaep_contract import AGAEPContractError


@dataclass(frozen=True)
class AGAEPTrainingConfig:
    """Phase 8D controls; values are proposals rather than selected settings."""

    feature_variant: str
    fanout_profile: str
    hops: int
    batch_size: int
    epochs: int
    seed_strategy: str
    loss: str
    focal_alpha: float
    focal_gamma: float
    discriminator_learning_rate: float
    generator_learning_rate: float
    weight_decay: float
    gradient_clip_norm: float
    adversarial_weight: float
    budget_penalty_weight: float
    max_removed_fraction: float
    generator_steps_per_batch: int
    early_stopping_patience: int
    random_seed: int
    device: str


def validate_agaep_training_config(raw: object) -> AGAEPTrainingConfig:
    """Reject balanced sampling, unbounded budgets and changed experiment scope."""
    fields = set(AGAEPTrainingConfig.__dataclass_fields__)
    if not isinstance(raw, dict) or set(raw) != fields | {"version", "status"}:
        raise AGAEPContractError("AGAEP training configuration keys changed")
    integers = {
        "hops",
        "batch_size",
        "epochs",
        "generator_steps_per_batch",
        "early_stopping_patience",
        "random_seed",
    }
    floats = (
        fields
        - integers
        - {"feature_variant", "fanout_profile", "seed_strategy", "loss", "device"}
    )
    if any(type(raw[key]) is not int for key in integers) or any(
        type(raw[key]) not in {int, float} or not isfinite(raw[key]) for key in floats
    ):
        raise AGAEPContractError("AGAEP training counts or rates are invalid")
    if (
        type(raw["version"]) is not int
        or raw["version"] != 1
        or raw["status"] != "experimental_unselected"
        or raw["feature_variant"] not in {"initial", "expanded"}
        or raw["fanout_profile"] not in {"fanout_5", "fanout_10", "fanout_20"}
        or raw["hops"] < 2
        or raw["hops"] % 2
        or raw["batch_size"] <= 0
        or raw["epochs"] <= 0
        or raw["seed_strategy"] != "natural"
        or raw["loss"] not in {"bce", "focal"}
        or not 0 < raw["focal_alpha"] < 1
        or raw["focal_gamma"] < 0
        or raw["discriminator_learning_rate"] <= 0
        or raw["generator_learning_rate"] <= 0
        or raw["weight_decay"] < 0
        or raw["gradient_clip_norm"] <= 0
        or raw["adversarial_weight"] < 0
        or raw["budget_penalty_weight"] < 0
        or not 0 <= raw["max_removed_fraction"] <= 1
        or raw["generator_steps_per_batch"] < 1
        or raw["early_stopping_patience"] < 1
        or raw["random_seed"] < 0
        or raw["device"] not in {"auto", "cpu", "cuda"}
    ):
        raise AGAEPContractError("AGAEP training proposal violates Phase 8D controls")
    return AGAEPTrainingConfig(**{name: raw[name] for name in fields})


def load_agaep_training_config(root: Path) -> AGAEPTrainingConfig:
    """Read the bounded experimental proposal from the repository."""
    return validate_agaep_training_config(
        read_unique_yaml(root / "configs/agaep/training.yaml")
    )
