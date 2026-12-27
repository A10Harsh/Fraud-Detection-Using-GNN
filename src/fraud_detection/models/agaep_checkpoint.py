"""Provenance-checked E1 initialization and resumable E3/E4 states."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from fraud_detection.models.agaep_contract import AGAEPContractError

if TYPE_CHECKING:
    from fraud_detection.models.agaep_generator import EdgeTypeAttentionGenerator
    from fraud_detection.models.hgnn import HGNN


def load_supervised_discriminator(
    path: Path, model: HGNN, *, fingerprint: str, device: torch.device
) -> None:
    """Initialize D from a verified E1 checkpoint without changing E1 optimizer/RNG."""
    state = torch.load(path, map_location=device, weights_only=True)
    required = {
        "schema_version",
        "fingerprint",
        "epoch",
        "best_epoch",
        "best_ap",
        "stale_epochs",
        "history",
        "model",
        "optimizer",
        "scheduler",
        "torch_rng",
        "cuda_rng",
    }
    if (
        not isinstance(state, dict)
        or set(state) != required
        or state["schema_version"] != 1
        or state["fingerprint"] != fingerprint
    ):
        raise AGAEPContractError("Supervised checkpoint schema or fingerprint changed")
    model.load_state_dict(state["model"])


def save_adversarial_checkpoint(
    path: Path,
    discriminator: HGNN,
    generator: EdgeTypeAttentionGenerator,
    discriminator_optimizer: torch.optim.Optimizer,
    generator_optimizer: torch.optim.Optimizer,
    *,
    epoch: int,
    best_epoch: int,
    best_ap: float,
    history: list[dict[str, object]],
    fingerprint: str,
) -> None:
    """Atomically preserve both model/optimizer states and portable RNG bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "schema_version": 1,
        "fingerprint": fingerprint,
        "epoch": epoch,
        "best_epoch": best_epoch,
        "best_ap": best_ap,
        "history": history,
        "discriminator": discriminator.state_dict(),
        "generator": generator.state_dict(),
        "discriminator_optimizer": discriminator_optimizer.state_dict(),
        "generator_optimizer": generator_optimizer.state_dict(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def load_adversarial_checkpoint(
    path: Path,
    discriminator: HGNN,
    generator: EdgeTypeAttentionGenerator,
    discriminator_optimizer: torch.optim.Optimizer,
    generator_optimizer: torch.optim.Optimizer,
    *,
    fingerprint: str,
    device: torch.device,
) -> dict[str, object]:
    """Resume both optimizer states after checking schema and run provenance."""
    state = torch.load(path, map_location=device, weights_only=True)
    required = {
        "schema_version",
        "fingerprint",
        "epoch",
        "best_epoch",
        "best_ap",
        "history",
        "discriminator",
        "generator",
        "discriminator_optimizer",
        "generator_optimizer",
        "torch_rng",
        "cuda_rng",
    }
    if (
        not isinstance(state, dict)
        or set(state) != required
        or state["schema_version"] != 1
        or state["fingerprint"] != fingerprint
    ):
        raise AGAEPContractError("Adversarial checkpoint schema or fingerprint changed")
    discriminator.load_state_dict(state["discriminator"])
    generator.load_state_dict(state["generator"])
    discriminator_optimizer.load_state_dict(state["discriminator_optimizer"])
    generator_optimizer.load_state_dict(state["generator_optimizer"])
    torch.set_rng_state(state["torch_rng"].cpu())
    if device.type == "cuda" and state["cuda_rng"]:
        torch.cuda.set_rng_state_all([rng.cpu() for rng in state["cuda_rng"]])
    return state
