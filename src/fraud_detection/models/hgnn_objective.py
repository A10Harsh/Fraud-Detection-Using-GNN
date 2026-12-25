"""Seed-only HGNN objectives and train-label seed selection proposals."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch.nn import functional as F

from fraud_detection.models.hgnn import HGNNContractError


def positive_class_weight(labels: torch.Tensor) -> float:
    """Calculate negatives/positives from training labels only."""
    if labels.ndim != 1 or labels.dtype != torch.long:
        raise HGNNContractError("Class weights need one-dimensional int64 labels")
    positives = int((labels == 1).sum())
    negatives = int((labels == 0).sum())
    if positives == 0 or negatives == 0 or positives + negatives != labels.numel():
        raise HGNNContractError("Class weighting needs both binary training classes")
    return negatives / positives


def select_training_seeds(
    labels: torch.Tensor,
    candidates: Sequence[int],
    *,
    strategy: str,
    random_seed: int,
) -> list[int]:
    """Return reproducible natural shuffle or majority undersampling of seed IDs."""
    if (
        strategy not in {"natural", "balanced"}
        or not candidates
        or len(set(candidates)) != len(candidates)
        or min(candidates) < 0
        or max(candidates) >= labels.numel()
    ):
        raise HGNNContractError("Invalid training seed strategy or candidate indices")
    selected = np.asarray(candidates, dtype=np.int64)
    generator = np.random.default_rng(random_seed)
    if strategy == "balanced":
        values = labels[selected].cpu().numpy()
        positive, negative = selected[values == 1], selected[values == 0]
        if not len(positive) or not len(negative):
            raise HGNNContractError("Balanced seeds need both training classes")
        count = min(len(positive), len(negative))
        selected = np.concatenate(
            (
                generator.choice(positive, count, replace=False),
                generator.choice(negative, count, replace=False),
            )
        )
    return generator.permutation(selected).tolist()


def seed_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    objective: str,
    positive_weight: float | None = None,
    focal_alpha: float = 0.25,
    focal_gamma: float = 2.0,
) -> torch.Tensor:
    """Compute mean BCE, weighted BCE or stable binary Focal Loss on seed logits."""
    if (
        logits.ndim != 1
        or labels.shape != logits.shape
        or labels.dtype != torch.long
        or not torch.all((labels == 0) | (labels == 1))
        or not torch.isfinite(logits).all()
        or objective not in {"bce", "weighted_bce", "focal"}
    ):
        raise HGNNContractError("Seed objective needs finite logits and binary labels")
    targets = labels.to(dtype=logits.dtype)
    if objective == "weighted_bce":
        if (
            positive_weight is None
            or not np.isfinite(positive_weight)
            or positive_weight <= 0
        ):
            raise HGNNContractError(
                "Weighted BCE needs a positive training-only weight"
            )
        weight = torch.tensor(positive_weight, dtype=logits.dtype, device=logits.device)
        return F.binary_cross_entropy_with_logits(logits, targets, pos_weight=weight)
    if objective == "bce":
        return F.binary_cross_entropy_with_logits(logits, targets)
    if not 0 < focal_alpha < 1 or focal_gamma < 0:
        raise HGNNContractError("Focal alpha and gamma are outside their domains")
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probability_correct = torch.exp(-bce)
    alpha = targets * focal_alpha + (1 - targets) * (1 - focal_alpha)
    return (alpha * (1 - probability_correct).pow(focal_gamma) * bce).mean()
