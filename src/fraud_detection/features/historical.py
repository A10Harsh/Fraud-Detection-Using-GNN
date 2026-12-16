"""Label-free, point-in-time transaction history in raw TransactionDT units."""

from __future__ import annotations

import hashlib
import json
import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import polars as pl

from fraud_detection.errors import DataValidationError
from fraud_detection.features.categorical import normalize_category
from fraud_detection.features.contracts import FeatureContract, read_unique_yaml
from fraud_detection.features.preprocessing import PreprocessingPlan


class HistoricalFeatureError(DataValidationError):
    """Raised for invalid historical input, configuration or state continuity."""


@dataclass(frozen=True)
class HistoricalConfig:
    """Provisional offline window and typed entities, separate from model approval."""

    window_raw_offsets: int
    entity_columns: tuple[str, ...]
    associated_column: str
    source_kinds: dict[str, str]


@dataclass
class _EntityHistory:
    count: int = 0
    last_offset: int | None = None
    amount_count: int = 0
    amount_mean: float = 0.0
    amount_m2: float = 0.0
    window: deque[tuple[int, int]] = field(default_factory=deque)
    window_count: int = 0
    associated: set[str] = field(default_factory=set)


@dataclass
class _PendingEntity:
    count: int = 0
    amounts: list[float] = field(default_factory=list)
    associated: set[str] = field(default_factory=set)


@dataclass
class HistoricalState:
    """Mutable sequential history; never a fitted preprocessing parameter."""

    config_digest: str
    pending_offset: int | None = None
    last_transaction_id: int | None = None
    global_window: deque[tuple[int, int]] = field(default_factory=deque)
    global_count: int = 0
    pending_count: int = 0
    entities: dict[tuple[str, str], _EntityHistory] = field(default_factory=dict)
    pending_entities: dict[tuple[str, str], _PendingEntity] = field(
        default_factory=dict
    )


def validate_historical_config(
    raw: object, plan: PreprocessingPlan, definitions: list[FeatureContract]
) -> HistoricalConfig:
    """Check a small conditional entity set against existing contracts and policy."""
    if (
        not isinstance(raw, dict)
        or set(raw)
        != {
            "version",
            "status",
            "window_raw_offsets",
            "entity_columns",
            "associated_column",
        }
        or raw["version"] != 1
        or raw["status"] != "proposed"
    ):
        raise HistoricalFeatureError(
            "Historical configuration needs version 1 proposal fields"
        )
    width = raw["window_raw_offsets"]
    if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
        raise HistoricalFeatureError("Window must be a positive integer raw offset")
    columns = raw["entity_columns"]
    if (
        not isinstance(columns, list)
        or not 1 <= len(columns) <= 2
        or any(not isinstance(name, str) for name in columns)
        or len(columns) != len(set(columns))
    ):
        raise HistoricalFeatureError("Choose one or two distinct typed entity columns")
    associated = raw["associated_column"]
    if not isinstance(associated, str) or associated in columns:
        raise HistoricalFeatureError("Associated entity needs a distinct column")
    if (
        plan.historical["observation_rule"] != "strictly_earlier_transaction_dt"
        or plan.historical["equal_offset_policy"] != "batch_before_update"
        or plan.historical["label_history"] != "forbidden_until_maturity_established"
    ):
        raise HistoricalFeatureError(
            "Existing strict-prior, tied-batch and label rules are required"
        )
    by_name = {item.name: item for item in definitions}
    kinds = plan.categorical["sources"]
    for name in [*columns, associated]:
        contract = by_name.get(name)
        if (
            contract is None
            or name not in kinds
            or "graph_entity" not in contract.semantic_roles
            or contract.experimental_eligibility != "conditional"
            or contract.prediction_time_availability == "unavailable"
        ):
            raise HistoricalFeatureError(
                f"{name}: typed conditional entity source required"
            )
    return HistoricalConfig(
        width,
        tuple(columns),
        associated,
        {name: kinds[name] for name in [*columns, associated]},
    )


def load_historical_config(
    path: Path, plan: PreprocessingPlan, definitions: list[FeatureContract]
) -> HistoricalConfig:
    """Load a proposed historical configuration with duplicate-key rejection."""
    return validate_historical_config(read_unique_yaml(path), plan, definitions)


def _digest(config: HistoricalConfig) -> str:
    payload = {
        "window_raw_offsets": config.window_raw_offsets,
        "entity_columns": config.entity_columns,
        "associated_column": config.associated_column,
        "source_kinds": config.source_kinds,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _columns(config: HistoricalConfig) -> dict[str, pl.DataType]:
    result: dict[str, pl.DataType] = {"txn_velocity_prior": pl.Int64}
    for name in config.entity_columns:
        prefix = "card1_reuse_prior" if name == "card1" else f"{name}_prior_count"
        result[prefix] = pl.Int64
        result[f"{name}_rolling_count"] = pl.Int64
        result[f"{name}_time_since_previous"] = pl.Int64
        result[f"{name}_amount_mean_prior"] = pl.Float64
        result[f"{name}_amount_std_prior"] = pl.Float64
        result[f"{name}_amount_ratio_prior"] = pl.Float64
        result[f"{name}_first_seen"] = pl.Int64
    result[f"{config.entity_columns[0]}_unique_{config.associated_column}_prior"] = (
        pl.Int64
    )
    return result


def _expire(window: deque[tuple[int, int]], cutoff: int) -> int:
    expired = 0
    while window and window[0][0] < cutoff:
        expired += window.popleft()[1]
    return expired


def _commit(state: HistoricalState) -> None:
    offset = state.pending_offset
    if offset is None:
        return
    if state.pending_count:
        state.global_window.append((offset, state.pending_count))
        state.global_count += state.pending_count
    for key, pending in state.pending_entities.items():
        history = state.entities.setdefault(key, _EntityHistory())
        history.count += pending.count
        history.last_offset = offset
        history.window.append((offset, pending.count))
        history.window_count += pending.count
        history.associated.update(pending.associated)
        for amount in pending.amounts:
            history.amount_count += 1
            delta = amount - history.amount_mean
            history.amount_mean += delta / history.amount_count
            history.amount_m2 += delta * (amount - history.amount_mean)
    state.pending_count = 0
    state.pending_entities.clear()


def _validate_frame(
    frame: pl.DataFrame, config: HistoricalConfig, state: HistoricalState
) -> tuple[list[int], list[int], list[float | None]]:
    required = {
        "TransactionID",
        "TransactionDT",
        "TransactionAmt",
        *config.entity_columns,
        config.associated_column,
    }
    if not isinstance(frame, pl.DataFrame) or set(frame.columns) != required:
        raise HistoricalFeatureError(
            f"Historical input needs exactly {sorted(required)}; "
            "omit labels and extra columns"
        )
    ids = frame["TransactionID"].to_list()
    offsets = frame["TransactionDT"].to_list()
    amounts = frame["TransactionAmt"].to_list()
    if any(isinstance(item, bool) or not isinstance(item, int) for item in ids) or len(
        ids
    ) != len(set(ids)):
        raise HistoricalFeatureError(
            "TransactionID must be unique integers for alignment"
        )
    if any(isinstance(item, bool) or not isinstance(item, int) for item in offsets):
        raise HistoricalFeatureError("TransactionDT must contain integer raw offsets")
    if any(
        offsets[index] > offsets[index + 1]
        or (offsets[index] == offsets[index + 1] and ids[index] >= ids[index + 1])
        for index in range(len(ids) - 1)
    ):
        raise HistoricalFeatureError(
            "Rows must be ordered by TransactionDT then TransactionID"
        )
    if (
        offsets
        and state.pending_offset is not None
        and offsets[0] < state.pending_offset
    ):
        raise HistoricalFeatureError(
            "Historical state cannot move backward in raw time"
        )
    if (
        offsets
        and offsets[0] == state.pending_offset
        and state.last_transaction_id is not None
        and ids[0] <= state.last_transaction_id
    ):
        raise HistoricalFeatureError(
            "Tied-offset chunks must continue in TransactionID order"
        )
    if any(
        value is not None
        and (isinstance(value, bool) or not isinstance(value, (int, float)))
        for value in amounts
    ):
        raise HistoricalFeatureError("TransactionAmt must be numeric or missing")
    return ids, offsets, amounts


def _prior_entity(
    output: dict[str, list[int | float | None]],
    name: str,
    token: str | None,
    current: int,
    amount: float | None,
    state: HistoricalState,
    config: HistoricalConfig,
    *,
    associated_count: bool,
) -> None:
    count_name = "card1_reuse_prior" if name == "card1" else f"{name}_prior_count"
    fields = [
        count_name,
        f"{name}_rolling_count",
        f"{name}_time_since_previous",
        f"{name}_amount_mean_prior",
        f"{name}_amount_std_prior",
        f"{name}_amount_ratio_prior",
        f"{name}_first_seen",
    ]
    if associated_count:
        fields.append(f"{name}_unique_{config.associated_column}_prior")
    if token is None:
        for field_name in fields:
            output[field_name].append(None)
        return
    history = state.entities.get((name, token))
    if history is not None:
        history.window_count -= _expire(
            history.window, current - config.window_raw_offsets
        )
    count = history.count if history else 0
    rolling = history.window_count if history else 0
    recency = (
        current - history.last_offset
        if history and history.last_offset is not None
        else None
    )
    mean = history.amount_mean if history and history.amount_count else None
    std = (
        math.sqrt(max(0.0, history.amount_m2 / history.amount_count))
        if history and history.amount_count
        else None
    )
    ratio = (
        float(amount) / mean
        if amount is not None
        and math.isfinite(float(amount))
        and mean is not None
        and mean != 0
        else None
    )
    values = [count, rolling, recency, mean, std, ratio, int(count == 0)]
    if associated_count:
        values.append(len(history.associated) if history else 0)
    for field_name, value in zip(fields, values, strict=True):
        output[field_name].append(value)


def transform_historical(
    frame: pl.DataFrame, config: HistoricalConfig, state: HistoricalState | None = None
) -> tuple[pl.DataFrame, HistoricalState]:
    """Compute strictly prior features, then hold each tied batch for later update."""
    digest = _digest(config)
    if state is None:
        state = HistoricalState(digest)
    if state.config_digest != digest:
        raise HistoricalFeatureError("Historical state configuration mismatch")
    ids, offsets, amounts = _validate_frame(frame, config, state)
    values = {
        name: frame[name].to_list()
        for name in [*config.entity_columns, config.associated_column]
    }
    output: dict[str, list[int | float | None]] = {
        name: [] for name in _columns(config)
    }
    for index, current in enumerate(offsets):
        if state.pending_offset != current:
            _commit(state)
            state.pending_offset = current
            state.global_count -= _expire(
                state.global_window, current - config.window_raw_offsets
            )
        output["txn_velocity_prior"].append(state.global_count)
        associated = normalize_category(
            values[config.associated_column][index],
            config.source_kinds[config.associated_column],
        )
        for name in config.entity_columns:
            token = normalize_category(values[name][index], config.source_kinds[name])
            _prior_entity(
                output,
                name,
                token,
                current,
                amounts[index],
                state,
                config,
                associated_count=name == config.entity_columns[0],
            )
            if token is not None:
                key = (name, token)
                pending = state.pending_entities.setdefault(key, _PendingEntity())
                pending.count += 1
                if amounts[index] is not None and math.isfinite(float(amounts[index])):
                    pending.amounts.append(float(amounts[index]))
                if name == config.entity_columns[0] and associated is not None:
                    pending.associated.add(associated)
        state.pending_count += 1
    if ids:
        state.last_transaction_id = ids[-1]
    columns: list[pl.Series] = [frame["TransactionID"]]
    columns.extend(
        pl.Series(name, output[name], dtype=dtype)
        for name, dtype in _columns(config).items()
    )
    return pl.DataFrame(columns), state
