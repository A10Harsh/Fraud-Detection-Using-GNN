"""Validated, explicitly experimental HGNN optimizer and sampling settings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from fraud_detection.features.contracts import read_unique_yaml
from fraud_detection.models.hgnn import HGNNContractError


@dataclass(frozen=True)
class HGNNTrainingConfig:
    """One unselected training proposal; no model promotion follows from a run."""

    feature_variant: str
    fanout_profile: str
    hops: int
    batch_size: int
    epochs: int
    seed_strategy: str
    loss: str
    focal_alpha: float
    focal_gamma: float
    learning_rate: float
    weight_decay: float
    gradient_clip_norm: float
    scheduler_factor: float
    scheduler_patience: int
    early_stopping_patience: int
    random_seed: int
    device: str


def validate_training_config(raw: object) -> HGNNTrainingConfig:
    """Guard the proposed settings and reject combined rebalancing methods."""
    fields = set(HGNNTrainingConfig.__dataclass_fields__)
    if not isinstance(raw, dict) or set(raw) != fields | {"version", "status"}:
        raise HGNNContractError("HGNN training configuration keys changed")
    if raw["version"] != 1 or raw["status"] != "experimental_unselected":
        raise HGNNContractError("HGNN training settings must remain experimental")
    integer_fields = (
        "hops",
        "batch_size",
        "epochs",
        "scheduler_patience",
        "early_stopping_patience",
        "random_seed",
    )
    if any(type(raw[name]) is not int for name in integer_fields):
        raise HGNNContractError("Training counts and seed must be integers")
    float_fields = (
        "focal_alpha",
        "focal_gamma",
        "learning_rate",
        "weight_decay",
        "gradient_clip_norm",
        "scheduler_factor",
    )
    if any(type(raw[name]) not in {int, float} for name in float_fields):
        raise HGNNContractError("Training rates and weights must be numeric")
    if (
        raw["feature_variant"] not in {"initial", "expanded"}
        or raw["fanout_profile"] not in {"fanout_5", "fanout_10", "fanout_20"}
        or raw["hops"] < 2
        or raw["hops"] % 2
        or raw["batch_size"] <= 0
        or raw["epochs"] <= 0
        or raw["seed_strategy"] not in {"natural", "balanced"}
        or raw["loss"] not in {"bce", "weighted_bce", "focal"}
        or raw["seed_strategy"] == "balanced"
        and raw["loss"] != "bce"
        or not 0 < raw["focal_alpha"] < 1
        or raw["focal_gamma"] < 0
        or raw["learning_rate"] <= 0
        or raw["weight_decay"] < 0
        or raw["gradient_clip_norm"] <= 0
        or not 0 < raw["scheduler_factor"] < 1
        or raw["scheduler_patience"] < 0
        or raw["early_stopping_patience"] <= 0
        or raw["random_seed"] < 0
        or raw["device"] not in {"auto", "cpu", "cuda"}
    ):
        raise HGNNContractError("Invalid or combined HGNN training proposal")
    return HGNNTrainingConfig(**{name: raw[name] for name in fields})


def load_training_config(root: Path) -> HGNNTrainingConfig:
    """Load the checked-in Phase 7D proposal without selecting hyperparameters."""
    return validate_training_config(
        read_unique_yaml(root / "configs/hgnn/training.yaml")
    )
