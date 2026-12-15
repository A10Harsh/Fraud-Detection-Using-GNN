"""Deterministic timestamp-group boundary selection without label inspection."""

from __future__ import annotations

import math
from collections.abc import Sequence

import polars as pl

from fraud_detection.errors import DataValidationError


def validate_proportions(values: Sequence[float]) -> tuple[float, float, float]:
    """Require three positive proportions summing to one."""
    if len(values) != 3 or any(
        not math.isfinite(value) or value <= 0 for value in values
    ):
        raise DataValidationError(
            "Split proportions must be three positive finite values"
        )
    if not math.isclose(sum(values), 1.0, rel_tol=0, abs_tol=1e-9):
        raise DataValidationError("Split proportions must sum to 1")
    return values[0], values[1], values[2]


def choose_boundaries(
    source: pl.LazyFrame, proportions: Sequence[float]
) -> tuple[int, int, int, int]:
    """Choose nearest cumulative timestamp-group cuts, with earlier ties.

    The first cut targets train proportion; the second targets train plus
    validation. Each of the three resulting periods must contain at least one
    complete timestamp group. Labels never influence cut selection.
    """
    train, validation, _ = validate_proportions(proportions)
    groups = (
        source.group_by("TransactionDT")
        .agg(pl.len().alias("rows"))
        .sort("TransactionDT")
        .with_columns(pl.col("rows").cum_sum().alias("cumulative"))
        .collect(engine="streaming")
    )
    if groups.height < 3:
        raise DataValidationError("Need at least three distinct TransactionDT values")
    times = groups["TransactionDT"].to_list()
    counts = groups["cumulative"].to_list()
    total = counts[-1]
    first = min(
        range(groups.height - 2),
        key=lambda index: (abs(counts[index] - total * train), index),
    )
    second = min(
        range(first + 1, groups.height - 1),
        key=lambda index: (abs(counts[index] - total * (train + validation)), index),
    )
    return times[first], times[second], counts[first], counts[second]
