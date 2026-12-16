"""Synthetic population drift and train-fitted vocabulary tests."""

import math

import numpy as np
import polars as pl
import pytest
from scipy.spatial.distance import jensenshannon

from fraud_detection.eda.drift import (
    categorical_drift,
    jensen_shannon_divergence,
    missingness_drift,
    numerical_drift,
    psi_from_counts,
    unseen_entities,
)


def test_identical_and_shifted_psi_and_wasserstein() -> None:
    same, bins = numerical_drift(
        [0, 1, 2, 3], [0, 1, 2, 3], feature="x", quantile_bins=2
    )
    assert same["psi"] == pytest.approx(0)
    assert same["wasserstein"] == pytest.approx(0)
    assert bins["train_count"].sum() == 4
    shifted, table = numerical_drift(
        [0, 1, 2, 3], [-1, 1, 3, 9], feature="x", quantile_bins=2
    )
    assert shifted["psi"] > 0
    assert shifted["wasserstein"] == pytest.approx(2)
    assert table.filter(pl.col("bin") == "underflow")["validation_count"][0] == 1
    assert table.filter(pl.col("bin") == "overflow")["validation_count"][0] == 1
    assert psi_from_counts([50, 50], [50, 50]) == pytest.approx(0)


def test_duplicate_boundaries_constant_missing_infinite() -> None:
    result, bins = numerical_drift(
        [2, 2, 2, None, math.inf], [1, 2, 3, None, -math.inf], feature="constant"
    )
    assert result["effective_finite_cuts"] == 1
    assert result["effective_bins_including_missing"] == 4
    assert result["normalized_wasserstein"] is None
    assert bins["train_count"].sum() == 5
    assert bins["validation_count"].sum() == 5
    assert (
        bins.filter(pl.col("bin") == "missing_or_nonfinite")["validation_count"][0] == 2
    )
    assert result["wasserstein"] == pytest.approx(2 / 3)


def test_psi_zero_probability_and_invalid() -> None:
    assert np.isfinite(psi_from_counts([10, 0], [0, 10]))
    with pytest.raises(ValueError):
        psi_from_counts([1, 2], [1])
    with pytest.raises(ValueError):
        numerical_drift([], [1], feature="x")
    with pytest.raises(ValueError):
        numerical_drift([None], [1], feature="x")


def test_js_divergence_is_symmetric_and_squared_distance() -> None:
    a, b = [9, 1], [1, 9]
    expected = jensenshannon(a, b, base=2)
    assert jensen_shannon_divergence(a, b) == pytest.approx(expected**2)
    assert jensen_shannon_divergence(a, b) == pytest.approx(
        jensen_shannon_divergence(b, a)
    )
    assert jensen_shannon_divergence(a, a) == pytest.approx(0)


def test_train_only_categories_rare_unknown_missing() -> None:
    summary, table = categorical_drift(
        ["a", "a", "b", None], ["a", "b", "new", None], feature="cat", minimum_support=2
    )
    assert summary["new_categories"] == 1
    assert summary["unseen_validation_count"] == 1
    assert summary["unseen_validation_rate_observed"] == pytest.approx(1 / 3)
    assert table.filter(pl.col("category") == "<RARE>")["train_count"][0] == 1
    assert table.filter(pl.col("category") == "<UNKNOWN>")["validation_count"][0] == 1
    assert table.filter(pl.col("category") == "<MISSING>")["validation_count"][0] == 1
    with pytest.raises(ValueError):
        categorical_drift([], ["a"], feature="cat")


def test_missingness_alignment_and_unseen_entity_states() -> None:
    train_missing = pl.DataFrame({"feature": ["x"], "missing_pct": [10.0]})
    validation_missing = pl.DataFrame({"feature": ["x"], "missing_pct": [20.0]})
    assert (
        missingness_drift(train_missing, validation_missing)["missing_change_pp"][0]
        == 10
    )
    train = pl.DataFrame({"card1": [1, 2], "DeviceType": ["mobile", None]})
    validation = pl.DataFrame(
        {"card1": [1, 3, None], "DeviceType": [None, "mobile", "new"]}
    )
    rows, overall = unseen_entities(train, validation, ["card1", "DeviceType"])
    assert (
        rows.filter(pl.col("feature") == "card1")["validation_unseen_transactions"][0]
        == 1
    )
    assert overall["transactions_with_any_unseen"] == 2
    assert overall["transactions_without_seen_entity_context"] == 1
    with pytest.raises(ValueError):
        unseen_entities(train, validation, ["missing"])
