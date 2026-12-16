"""Synthetic tests for rank tests, categorical association and MI."""

import numpy as np
import pytest

from fraud_detection.eda.statistics import (
    adjust_missingness_family,
    chi_square_categories,
    cliffs_delta_from_u,
    mann_whitney_summary,
    mutual_information_scores,
)


def test_mann_whitney_direction_ties_and_finite_filter() -> None:
    result = mann_whitney_summary(
        np.array([3, 4, 4, np.nan]), np.array([1, 1, 2, np.inf]), minimum_group=2
    )
    assert result["status"] == "tested"
    assert result["fraud_n"] == 3 and result["legitimate_n"] == 3
    assert result["u_statistic"] == pytest.approx(9)
    assert result["cliffs_delta"] == pytest.approx(1)
    assert cliffs_delta_from_u(0, 2, 3) == -1


def test_mann_whitney_skips_and_invalid_inputs() -> None:
    assert (
        mann_whitney_summary(np.array([1]), np.array([2]), minimum_group=2)["status"]
        == "insufficient_group"
    )
    assert (
        mann_whitney_summary(np.array([1, 1]), np.array([1, 1]), minimum_group=2)[
            "status"
        ]
        == "constant"
    )
    with pytest.raises(ValueError):
        mann_whitney_summary(np.ones((2, 2)), np.ones(2))
    with pytest.raises(ValueError):
        cliffs_delta_from_u(1, 0, 2)


def test_categorical_chi_square_effect_and_sparse_guard() -> None:
    tested = chi_square_categories(np.array([[80, 20], [20, 20]]))
    assert tested["status"] == "tested"
    assert tested["degrees_freedom"] == 1
    assert 0 < tested["cramers_v"] < 1
    assert (
        chi_square_categories(np.array([[100, 1], [1, 0]]))["status"]
        == "sparse_expected"
    )
    with pytest.raises(ValueError):
        chi_square_categories(np.array([[1, -1], [1, 2]]))


def test_mutual_information_is_reproducible_and_validated() -> None:
    labels = np.tile([0, 1], 100)
    features = np.column_stack([labels, np.arange(200) % 3]).astype(float)
    first = mutual_information_scores(features, labels, [True, True], seed=42)
    second = mutual_information_scores(features, labels, [True, True], seed=42)
    assert np.array_equal(first, second)
    assert first[0] > first[1]
    with pytest.raises(ValueError):
        mutual_information_scores(features, labels, [True])
    with pytest.raises(ValueError):
        mutual_information_scores(np.array([[np.nan], [1]]), np.array([0, 1]), [False])


def test_bh_family_keeps_skipped_hypotheses() -> None:
    rows = [
        {"status": "tested", "p_value": 0.01},
        {"status": "tested", "p_value": 0.2},
        {"status": "sparse_expected", "p_value": None},
    ]
    adjusted = adjust_missingness_family(rows)
    assert adjusted[0]["adjusted_p_value"] == pytest.approx(0.02)
    assert adjusted[2]["adjusted_p_value"] is None
    with pytest.raises(ValueError, match="probabilities"):
        adjust_missingness_family([{"status": "tested", "p_value": 1.2}])
