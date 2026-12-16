"""CPU-only point-in-time history tests using synthetic transactions."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import polars as pl
import pytest

from fraud_detection.features.contracts import load_contract
from fraud_detection.features.historical import (
    HistoricalFeatureError,
    load_historical_config,
    transform_historical,
    validate_historical_config,
)
from fraud_detection.features.preprocessing import load_preprocessing_plan

ROOT = Path(__file__).resolve().parents[1]
DEFINITIONS = load_contract(ROOT / "configs/features/feature_contract.yaml")
PLAN = load_preprocessing_plan(
    ROOT / "configs/features/preprocessing.yaml", DEFINITIONS
)
CONFIG = load_historical_config(
    ROOT / "configs/features/historical.yaml", PLAN, DEFINITIONS
)
SHORT = replace(CONFIG, window_raw_offsets=2)


def rows(
    offsets: list[int],
    *,
    ids: list[int] | None = None,
    amounts: list[float | None] | None = None,
    card1: list[float | None] | None = None,
    card2: list[float | None] | None = None,
    devices: list[str | None] | None = None,
) -> pl.DataFrame:
    """Create a sorted fixture with only allowed historical input fields."""
    count = len(offsets)
    return pl.DataFrame(
        {
            "TransactionID": ids if ids is not None else list(range(1, count + 1)),
            "TransactionDT": offsets,
            "TransactionAmt": amounts if amounts is not None else [10.0] * count,
            "card1": card1 if card1 is not None else [1.0] * count,
            "card2": card2 if card2 is not None else [1.0] * count,
            "DeviceType": devices if devices is not None else ["mobile"] * count,
        }
    )


def test_strict_prior_ties_and_rolling_boundary() -> None:
    result, _ = transform_historical(rows([10, 10, 11, 12, 13]), SHORT)
    assert result["TransactionID"].to_list() == [1, 2, 3, 4, 5]
    assert result["txn_velocity_prior"].to_list() == [0, 0, 2, 3, 2]
    assert result["card1_reuse_prior"].to_list() == [0, 0, 2, 3, 4]
    assert result["card1_rolling_count"].to_list() == [0, 0, 2, 3, 2]
    assert result["card1_time_since_previous"].to_list() == [None, None, 1, 1, 1]
    assert result["card1_first_seen"].to_list() == [1, 1, 0, 0, 0]


def test_amount_statistics_ratio_zero_and_missing() -> None:
    frame = rows(
        [1, 1, 2, 3, 4],
        amounts=[0.0, 0.0, 6.0, None, 12.0],
    )
    result, _ = transform_historical(frame, SHORT)
    assert result["card1_amount_mean_prior"].to_list() == [None, None, 0.0, 2.0, 2.0]
    assert result["card1_amount_ratio_prior"].to_list() == [None, None, None, None, 6.0]
    assert result["card1_amount_std_prior"][3] == pytest.approx(2.8284271247461903)


def test_missing_entities_do_not_form_shared_identity() -> None:
    frame = rows(
        [1, 2, 3, 4],
        card1=[None, None, 2.0, 2.0],
        card2=[1.0, 1.0, 1.0, 1.0],
    )
    result, _ = transform_historical(frame, SHORT)
    assert result["card1_reuse_prior"].to_list() == [None, None, 0, 1]
    assert result["card1_first_seen"].to_list() == [None, None, 1, 0]
    assert result["card2_prior_count"].to_list() == [0, 1, 2, 3]
    assert result["card1_amount_mean_prior"].to_list() == [None, None, None, 10.0]


def test_typed_entity_isolation_and_prior_unique_association() -> None:
    frame = rows(
        [1, 2, 3, 4],
        card1=[1.0, 2.0, 1.0, 1.0],
        card2=[2.0, 1.0, 1.0, 1.0],
        devices=["mobile", "desktop", "desktop", None],
    )
    result, _ = transform_historical(frame, SHORT)
    assert result["card1_reuse_prior"].to_list() == [0, 0, 1, 2]
    assert result["card2_prior_count"].to_list() == [0, 0, 1, 2]
    assert result["card1_unique_DeviceType_prior"].to_list() == [0, 0, 1, 2]


def test_chunk_continuity_inside_tied_offset_and_future_append_invariance() -> None:
    frame = rows([1, 2, 2, 3, 4])
    whole, _ = transform_historical(frame, SHORT)
    first, state = transform_historical(frame.slice(0, 2), SHORT)
    second, state = transform_historical(frame.slice(2), SHORT, state)
    assert pl.concat([first, second]).equals(whole)
    assert state.pending_offset == 4
    assert state.pending_count == 1
    prefix, _ = transform_historical(frame.slice(0, 3), SHORT)
    assert prefix.equals(whole.slice(0, 3))
    _, tied_state = transform_historical(rows([2], ids=[5]), SHORT)
    with pytest.raises(HistoricalFeatureError, match="TransactionID order"):
        transform_historical(rows([2], ids=[4]), SHORT, tied_state)


def test_empty_window_and_missing_association() -> None:
    frame = rows([1, 5], devices=[None, "mobile"])
    result, _ = transform_historical(frame, SHORT)
    assert result["txn_velocity_prior"].to_list() == [0, 0]
    assert result["card1_reuse_prior"].to_list() == [0, 1]
    assert result["card1_rolling_count"].to_list() == [0, 0]
    assert result["card1_unique_DeviceType_prior"].to_list() == [0, 0]


def test_labels_extra_columns_and_unsorted_rows_rejected() -> None:
    frame = rows([1, 2])
    with pytest.raises(HistoricalFeatureError, match="omit labels"):
        transform_historical(frame.with_columns(isFraud=pl.lit(1)), SHORT)
    with pytest.raises(HistoricalFeatureError, match="ordered"):
        transform_historical(rows([2, 1]), SHORT)
    with pytest.raises(HistoricalFeatureError, match="unique integers"):
        transform_historical(rows([1, 2], ids=[1, 1]), SHORT)


def test_state_config_and_backward_guard() -> None:
    frame = rows([1, 2, 3])
    _, state = transform_historical(frame, SHORT)
    with pytest.raises(HistoricalFeatureError, match="configuration mismatch"):
        transform_historical(rows([4]), CONFIG, state)
    with pytest.raises(HistoricalFeatureError, match="backward"):
        transform_historical(rows([2]), SHORT, state)


def test_configuration_rejects_unsafe_window_and_source() -> None:
    raw = {
        "version": 1,
        "status": "proposed",
        "window_raw_offsets": 2,
        "entity_columns": ["card1"],
        "associated_column": "DeviceType",
    }
    assert validate_historical_config(raw, PLAN, DEFINITIONS).window_raw_offsets == 2
    with pytest.raises(HistoricalFeatureError, match="positive integer"):
        validate_historical_config({**raw, "window_raw_offsets": 0}, PLAN, DEFINITIONS)
    with pytest.raises(HistoricalFeatureError, match="typed conditional"):
        validate_historical_config(
            {**raw, "entity_columns": ["TransactionID"]}, PLAN, DEFINITIONS
        )
