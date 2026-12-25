"""Seed-supervised HGNN optimization and chronological validation replay."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from fraud_detection.graph.temporal_replay import TemporalValidationReplay
from fraud_detection.models.evaluation import evaluate_binary
from fraud_detection.models.hgnn import HGNNContractError
from fraud_detection.models.hgnn_checkpoint import load_checkpoint, save_checkpoint
from fraud_detection.models.hgnn_objective import (
    positive_class_weight,
    seed_loss,
    select_training_seeds,
)
from fraud_detection.models.minibatch import (
    build_validation_batch,
    iter_training_batches,
)

if TYPE_CHECKING:
    from fraud_detection.graph.architecture import GraphArchitecture
    from fraud_detection.graph.sampling import TemporalNeighborSampler
    from fraud_detection.models.hgnn import HGNN
    from fraud_detection.models.hgnn_training_config import HGNNTrainingConfig
    from fraud_detection.models.hgnn_validation_data import ValidationInputs


@dataclass(frozen=True)
class TrainingResult:
    """Best validation-AP checkpoint and per-epoch observed metrics."""

    best_epoch: int
    best_validation_ap: float
    history: tuple[dict[str, object], ...]
    best_checkpoint: Path
    latest_checkpoint: Path


def select_device(requested: str) -> torch.device:
    """Use CUDA when requested and available; otherwise use portable CPU."""
    if requested not in {"auto", "cpu", "cuda"}:
        raise HGNNContractError("Device must be auto, cpu or cuda")
    if requested == "cuda" and not torch.cuda.is_available():
        raise HGNNContractError("CUDA was requested but is unavailable")
    return torch.device(
        "cuda" if requested != "cpu" and torch.cuda.is_available() else "cpu"
    )


def _checked_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    config: HGNNTrainingConfig,
    positive_weight: float | None,
) -> torch.Tensor:
    value = seed_loss(
        logits,
        labels,
        objective=config.loss,
        positive_weight=positive_weight,
        focal_alpha=config.focal_alpha,
        focal_gamma=config.focal_gamma,
    )
    if not torch.isfinite(value):
        raise HGNNContractError("Non-finite HGNN seed loss")
    return value


def train_one_epoch(
    model: HGNN,
    sampler: TemporalNeighborSampler,
    architecture: GraphArchitecture,
    features: torch.Tensor,
    labels: torch.Tensor,
    references: list[int],
    config: HGNNTrainingConfig,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    positive_weight: float | None,
) -> float:
    """Update parameters using labels of designated seeds, never context nodes."""
    model.train()
    loss_sum = 0.0
    for batch in iter_training_batches(
        sampler,
        references,
        features,
        labels,
        architecture,
        batch_size=config.batch_size,
        hops=config.hops,
    ):
        graph = batch.graph.to(device)
        seed_indices = batch.seed_indices.to(device)
        targets = batch.labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(graph, seed_indices).logits
        loss = _checked_loss(logits, targets, config, positive_weight)
        loss.backward()
        if any(
            parameter.grad is not None and not torch.isfinite(parameter.grad).all()
            for parameter in model.parameters()
        ):
            raise HGNNContractError("Non-finite HGNN parameter gradient")
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), config.gradient_clip_norm, error_if_nonfinite=True
        )
        if not torch.isfinite(gradient_norm):
            raise HGNNContractError("Non-finite HGNN gradient norm")
        optimizer.step()
        loss_sum += float(loss.detach()) * len(batch.seed_references)
    return loss_sum / len(references)


def _score_training(
    model: HGNN,
    sampler: TemporalNeighborSampler,
    architecture: GraphArchitecture,
    features: torch.Tensor,
    labels: torch.Tensor,
    references: list[int],
    config: HGNNTrainingConfig,
    device: torch.device,
    positive_weight: float | None,
) -> dict[str, float | int | dict[str, int]]:
    model.eval()
    logits_parts = []
    label_parts = []
    with torch.inference_mode():
        for batch in iter_training_batches(
            sampler,
            references,
            features,
            labels,
            architecture,
            batch_size=config.batch_size,
            hops=config.hops,
        ):
            logits_parts.append(
                model(
                    batch.graph.to(device), batch.seed_indices.to(device)
                ).logits.cpu()
            )
            label_parts.append(batch.labels)
    logits = torch.cat(logits_parts)
    targets = torch.cat(label_parts)
    loss = _checked_loss(logits, targets, config, positive_weight)
    metrics = evaluate_binary(targets.numpy(), torch.sigmoid(logits).numpy())
    return {"loss": float(loss), **metrics}


def evaluate_chronological_validation(
    model: HGNN,
    sampler: TemporalNeighborSampler,
    architecture: GraphArchitecture,
    inputs: ValidationInputs,
    config: HGNNTrainingConfig,
    device: torch.device,
    positive_weight: float | None,
) -> dict[str, float | int | dict[str, int]]:
    """Score every tied offset before publishing it to later validation history."""
    replay = TemporalValidationReplay(sampler.index)
    model.eval()
    logits_parts = []
    labels_parts = []
    with torch.inference_mode():
        for tied in inputs.tied_batches:
            # Chunk a large tie without committing any part before all scores exist.
            for start in range(0, len(tied), config.batch_size):
                chunk = tied[start : start + config.batch_size]
                batch = build_validation_batch(
                    sampler,
                    replay,
                    chunk,
                    inputs.feature_rows,
                    architecture,
                    batch_size=config.batch_size,
                    hops=config.hops,
                )
                logits = model(
                    batch.graph.to(device), batch.seed_indices.to(device)
                ).logits
                logits_parts.append(logits.cpu())
                positions = [
                    ref - inputs.base_reference for ref in batch.seed_references
                ]
                labels_parts.append(inputs.labels[positions])
            replay.commit_batch(tied)
    logits = torch.cat(logits_parts)
    targets = torch.cat(labels_parts)
    if targets.numel() != inputs.labels.numel():
        raise HGNNContractError("Validation replay did not score every natural seed")
    loss = _checked_loss(logits, targets, config, positive_weight)
    metrics = evaluate_binary(targets.numpy(), torch.sigmoid(logits).numpy())
    return {"loss": float(loss), **metrics}


def fit_hgnn(
    model: HGNN,
    sampler: TemporalNeighborSampler,
    architecture: GraphArchitecture,
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    train_candidates: list[int],
    validation: ValidationInputs,
    config: HGNNTrainingConfig,
    output_dir: Path,
    *,
    fingerprint: str,
    resume: bool = False,
) -> TrainingResult:
    """Fit requested seeds and select checkpoints by natural validation AP."""
    if (
        train_features.shape[0] != sampler.index.training_count
        or train_labels.shape != (sampler.index.training_count,)
        or not train_candidates
        or validation.base_reference != sampler.index.training_count
        or validation.training_sha256 not in fingerprint
        or not torch.equal(
            validation.feature_rows[: sampler.index.training_count], train_features
        )
        or train_features.shape[1] != model.feature_dim
        or len(validation.feature_names) != model.feature_dim
        or config.feature_variant
        != ("initial" if model.feature_dim == 6 else "expanded")
        or sampler.profile.name != config.fanout_profile
        or config.seed_strategy == "balanced"
        and config.loss != "bce"
    ):
        raise HGNNContractError("HGNN training inputs or provenance changed")
    stable_config = asdict(config)
    stable_config.pop("epochs")  # Extending a run preserves its other choices.
    checkpoint_fingerprint = hashlib.sha256(
        json.dumps(
            {
                "external": fingerprint,
                "training_config": stable_config,
                "training_references": train_candidates,
                "validation_ids": [
                    seed.transaction_id
                    for group in validation.tied_batches
                    for seed in group
                ],
                "feature_names": validation.feature_names,
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    device = select_device(config.device)
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=config.scheduler_factor,
        patience=config.scheduler_patience,
    )
    positive_weight = (
        positive_class_weight(train_labels[train_candidates])
        if config.loss == "weighted_bce"
        else None
    )
    best_path = output_dir / "best.pt"
    latest_path = output_dir / "latest.pt"
    start_epoch, best_epoch, best_ap, stale = 0, 0, -math.inf, 0
    history: list[dict[str, object]] = []
    if resume:
        state = load_checkpoint(
            latest_path,
            model,
            optimizer,
            scheduler,
            fingerprint=checkpoint_fingerprint,
            device=device,
        )
        start_epoch = int(state["epoch"])
        best_epoch, best_ap = int(state["best_epoch"]), float(state["best_ap"])
        stale, history = int(state["stale_epochs"]), list(state["history"])
    for epoch in range(start_epoch + 1, config.epochs + 1):
        selected = select_training_seeds(
            train_labels,
            train_candidates,
            strategy=config.seed_strategy,
            random_seed=config.random_seed + epoch,
        )
        optimization_loss = train_one_epoch(
            model,
            sampler,
            architecture,
            train_features,
            train_labels,
            selected,
            config,
            optimizer,
            device,
            positive_weight,
        )
        training = _score_training(
            model,
            sampler,
            architecture,
            train_features,
            train_labels,
            train_candidates,
            config,
            device,
            positive_weight,
        )
        measured = evaluate_chronological_validation(
            model, sampler, architecture, validation, config, device, positive_weight
        )
        ap = float(measured["average_precision"])
        if not math.isfinite(ap):
            raise HGNNContractError("Validation AP is non-finite")
        scheduler.step(ap)
        improved = ap > best_ap
        best_epoch, best_ap, stale = (
            (epoch, ap, 0) if improved else (best_epoch, best_ap, stale + 1)
        )
        history.append(
            {
                "epoch": epoch,
                "optimization_loss": optimization_loss,
                "train": training,
                "validation": measured,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "training_seeds": len(selected),
                "seed_strategy": config.seed_strategy,
            }
        )
        state_args = dict(
            epoch=epoch,
            best_epoch=best_epoch,
            best_ap=best_ap,
            stale_epochs=stale,
            history=history,
            fingerprint=checkpoint_fingerprint,
        )
        save_checkpoint(latest_path, model, optimizer, scheduler, **state_args)
        if improved:
            save_checkpoint(best_path, model, optimizer, scheduler, **state_args)
        if stale >= config.early_stopping_patience:
            break
    if best_epoch == 0:
        raise HGNNContractError("No validation AP checkpoint was selected")
    best_state = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(best_state["model"])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    return TrainingResult(best_epoch, best_ap, tuple(history), best_path, latest_path)
