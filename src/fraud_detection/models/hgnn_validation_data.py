"""Frozen-feature, ID-aligned chronological HGNN validation inputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from fraud_detection.models.hgnn import HGNNContractError

if TYPE_CHECKING:
    from fraud_detection.features.assembly import AssembledFeatures
    from fraud_detection.features.categorical import FittedCategorical
    from fraud_detection.features.numerical import FittedNumerical
    from fraud_detection.graph.serialization import PortableGraphBundle
    from fraud_detection.graph.temporal_replay import ValidationSeed


@dataclass(frozen=True)
class ValidationInputs:
    """Frozen training prefix, aligned later rows and natural-prevalence labels."""

    feature_rows: torch.Tensor
    labels: torch.Tensor
    tied_batches: tuple[tuple[ValidationSeed, ...], ...]
    base_reference: int
    feature_names: tuple[str, ...]
    training_sha256: str


def prepare_validation_inputs(
    bundle: PortableGraphBundle,
    variant: str,
    assembled: AssembledFeatures,
    numerical: FittedNumerical,
    categorical: FittedCategorical,
    tied_batches: tuple[tuple[ValidationSeed, ...], ...],
    validation_labels: torch.Tensor,
) -> ValidationInputs:
    """Attest frozen fit hashes and exact validation ID/reference order."""
    if variant not in {"initial", "expanded"} or not tied_batches:
        raise HGNNContractError("Unknown graph feature variant or empty validation")
    manifest = bundle.manifest
    training_hash = manifest["training_sha256"]
    expected_names = tuple(manifest["features"][variant]["names"])
    seeds = [seed for group in tied_batches for seed in group]
    base = bundle.temporal_index.training_count
    references = [seed.reference for seed in seeds]
    ids = [seed.transaction_id for seed in seeds]
    offsets = [seed.offset for seed in seeds]
    if (
        numerical.model != "hgnn"
        or numerical.manifest["training_sha256"] != training_hash
        or categorical.manifest["training_sha256"] != training_hash
        or numerical.manifest["contract_sha256"]
        != categorical.manifest["contract_sha256"]
        or tuple(assembled.values.columns) != expected_names
        or assembled.transaction_ids.to_list() != ids
        or references != list(range(base, base + len(seeds)))
        or any(offset <= int(bundle.temporal_index.offsets[-1]) for offset in offsets)
        or offsets != sorted(offsets)
        or validation_labels.dtype != torch.long
        or validation_labels.shape != (len(seeds),)
        or not torch.all((validation_labels == 0) | (validation_labels == 1))
    ):
        raise HGNNContractError("Validation alignment or frozen fit provenance changed")
    matrix = torch.from_numpy(assembled.values.to_numpy().astype(np.float32, copy=True))
    training = bundle.views[variant]["txn"].x
    if not torch.isfinite(matrix).all() or matrix.shape[1] != training.shape[1]:
        raise HGNNContractError("Validation graph features must be finite and aligned")
    return ValidationInputs(
        torch.cat((training, matrix)),
        validation_labels.clone(),
        tied_batches,
        base,
        expected_names,
        training_hash,
    )
