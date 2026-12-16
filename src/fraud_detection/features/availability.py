"""Validate point-in-time and typed-entity policies without computing features."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from fraud_detection.errors import DataValidationError
from fraud_detection.features.contracts import STRICT_PRIOR_CUTOFF


class AvailabilityError(DataValidationError):
    """Raised when a proposed feature plan violates temporal availability."""


@dataclass(frozen=True)
class OffsetBatch:
    """Rows sharing one raw offset and the last offset available before them."""

    raw_offset: int
    row_indices: tuple[int, ...]
    prior_max_offset: int | None


def offset_batches(offsets: Sequence[int]) -> tuple[OffsetBatch, ...]:
    """Group sorted raw offsets so tied rows share one pre-update state."""
    batches: list[OffsetBatch] = []
    previous: int | None = None
    indices: list[int] = []
    for index, offset in enumerate(offsets):
        if isinstance(offset, bool) or not isinstance(offset, int):
            raise AvailabilityError("TransactionDT offsets must be integer raw units")
        if previous is not None and offset < previous:
            raise AvailabilityError("TransactionDT offsets must be nondecreasing")
        if previous is not None and offset != previous:
            prior = batches[-1].raw_offset if batches else None
            batches.append(OffsetBatch(previous, tuple(indices), prior))
            indices = []
        indices.append(index)
        previous = offset
    if previous is not None:
        prior = batches[-1].raw_offset if batches else None
        batches.append(OffsetBatch(previous, tuple(indices), prior))
    return tuple(batches)


def assert_strictly_prior(prior_offsets: Sequence[int], current_offset: int) -> None:
    """Reject future and same-offset observations as historical context."""
    if isinstance(current_offset, bool) or not isinstance(current_offset, int):
        raise AvailabilityError("Current TransactionDT must be an integer raw offset")
    if any(
        isinstance(offset, bool)
        or not isinstance(offset, int)
        or offset >= current_offset
        for offset in prior_offsets
    ):
        raise AvailabilityError(
            "Historical observations must have strictly earlier TransactionDT"
        )


def validate_temporal_policy(raw: object) -> dict[str, Any]:
    """Require raw-unit, batch-before-update and label-maturity safeguards."""
    if not isinstance(raw, dict):
        raise AvailabilityError("Historical policy must be a mapping")
    required = {
        "time_column": "TransactionDT",
        "time_unit": "raw_relative",
        "observation_rule": STRICT_PRIOR_CUTOFF,
        "equal_offset_policy": "batch_before_update",
        "cold_start_count": "zero",
        "cold_start_recency": "missing",
        "label_history": "forbidden_until_maturity_established",
        "state_artifact_kind": "historical_state",
    }
    if raw != required:
        raise AvailabilityError(f"Historical policy must match {required}")
    return raw


def validate_entity_policy(raw: object) -> dict[str, Any]:
    """Require train-only vocabularies and distinct missing/unseen handling."""
    if not isinstance(raw, dict) or set(raw) != {
        "vocabulary_fit",
        "missing_token",
        "unseen_token",
        "namespace_policy",
        "hub_mitigation_candidates",
    }:
        raise AvailabilityError("Entity policy fields are missing or unexpected")
    if raw["vocabulary_fit"] != "train_only" or raw["namespace_policy"] != "per_type":
        raise AvailabilityError(
            "Entity vocabularies must be train-fitted and type-specific"
        )
    missing = raw["missing_token"]
    unseen = raw["unseen_token"]
    if (
        not all(isinstance(value, str) and value for value in (missing, unseen))
        or missing == unseen
    ):
        raise AvailabilityError("Missing and unseen entity tokens must be distinct")
    choices = {
        "relation_ablation",
        "degree_cap_experiment",
        "neighbor_sampling_experiment",
    }
    proposed = raw["hub_mitigation_candidates"]
    if (
        not isinstance(proposed, list)
        or not proposed
        or any(not isinstance(item, str) for item in proposed)
        or len(proposed) != len(set(proposed))
        or set(proposed) - choices
    ):
        raise AvailabilityError("Hub mitigations must be unique documented candidates")
    return raw
