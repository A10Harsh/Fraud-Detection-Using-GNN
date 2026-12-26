"""Portable, resumable HGNN model and optimizer checkpoints."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from fraud_detection.models.hgnn import HGNNContractError

if TYPE_CHECKING:
    from fraud_detection.models.hgnn import HGNN


def save_checkpoint(
    path: Path,
    model: HGNN,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
    *,
    epoch: int,
    best_epoch: int,
    best_ap: float,
    stale_epochs: int,
    history: list[dict[str, object]],
    fingerprint: str,
) -> None:
    """Atomically write a portable state dictionary outside Git."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "fingerprint": fingerprint,
        "epoch": epoch,
        "best_epoch": best_epoch,
        "best_ap": best_ap,
        "stale_epochs": stale_epochs,
        "history": history,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_checkpoint(
    path: Path,
    model: HGNN,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
    *,
    fingerprint: str,
    device: torch.device,
) -> dict[str, object]:
    """Restore trusted, schema-checked weights and optimizer/RNG state."""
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
        raise HGNNContractError("Checkpoint schema or data/config fingerprint changed")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    torch.set_rng_state(state["torch_rng"].cpu())
    if device.type == "cuda" and state["cuda_rng"]:
        # map_location can move saved CUDA RNG byte tensors onto the model device.
        # PyTorch's CUDA RNG setter requires CPU byte tensors in the same device order.
        torch.cuda.set_rng_state_all([rng.cpu() for rng in state["cuda_rng"]])
    return state
