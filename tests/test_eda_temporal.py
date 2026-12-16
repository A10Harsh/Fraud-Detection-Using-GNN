"""Synthetic tests for raw-time aggregation and leakage-aware windows."""

import numpy as np
import polars as pl
import pytest

from fraud_detection.eda.temporal import (
    chronological_periods,
    lag_autocorrelation,
    rolling_temporal_summary,
    temporal_windows,
    time_structure,
)


def sample() -> pl.DataFrame:
    """Create tied timestamps, an empty bin and exact boundaries."""
    return pl.DataFrame(
        {
            "TransactionDT": [10, 10, 20, 40],
            "isFraud": [1, 0, 1, 0],
            "TransactionAmt": [10.0, 20.0, 30.0, 40.0],
            "addr1": [1.0, None, 2.0, 2.0],
            "ProductCD": ["C", "W", "C", "W"],
            "C1": [1.0, 2.0, 3.0, 4.0],
        }
    )


def test_boundaries_ties_empty_bin_and_gaps() -> None:
    windows = temporal_windows(sample(), width=10)
    assert windows["transactions"].to_list() == [2, 1, 0, 1]
    assert windows["fraud"].to_list() == [1, 1, 0, 0]
    assert windows["fraud_rate"].to_list() == [0.5, 1.0, None, 0.0]
    assert windows["start_raw"].to_list() == [10, 20, 30, 40]
    structure = time_structure(sample())
    assert structure["timestamps_with_ties"] == 1
    assert structure["transactions_at_tied_timestamps"] == 2
    assert structure["maximum_unique_gap_raw"] == 20


def test_rolling_rate_is_count_weighted_and_median_uses_transactions() -> None:
    windows = temporal_windows(sample(), width=10)
    result = rolling_temporal_summary(windows, sample(), width=10, window_bins=2)
    assert result["rolling_fraud_rate"].to_list() == [0.5, 2 / 3, 1.0, 0.0]
    assert result["rolling_median_amount"][1] == 20
    assert result["rolling_fraud_amount"][1] == 40


def test_periods_and_acf() -> None:
    periods = chronological_periods(sample(), periods=2)
    assert periods["transactions"].to_list() == [3, 1]
    assert lag_autocorrelation(np.array([1, 2, 3, 4]), lag=1) == pytest.approx(1)
    assert lag_autocorrelation(np.array([1, 1, 1, 1]), lag=1) is None


def test_invalid_and_zero_fraud_denominator() -> None:
    with pytest.raises(ValueError):
        temporal_windows(sample(), width=0)
    with pytest.raises(ValueError):
        temporal_windows(sample().head(0), width=10)
    zero = sample().with_columns(pl.lit(0).alias("isFraud"))
    result = temporal_windows(zero, width=10)
    assert result["fraud_lift"].null_count() == result.height
    with pytest.raises(ValueError):
        rolling_temporal_summary(result, zero, width=10, window_bins=0)
