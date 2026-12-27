"""Frozen held-out feature replay and typed temporal index extension."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from fraud_detection.models.phase9a_standalone import ENTITIES, FEATURES, StandaloneData


def _prior_counts(times: np.ndarray, card1: pd.Series) -> np.ndarray:
    """Count only earlier same-card rows, excluding tied offsets and null cards."""
    result = np.zeros(len(times), dtype=np.int64)
    positions = (
        pd.Series(np.arange(len(times)))
        .groupby(card1, sort=False, dropna=True)
        .indices.values()
    )
    for group in positions:
        local_times = times[group]
        result[group] = np.searchsorted(local_times, local_times, side="left")
    return result


def _historical_features(
    previous_times: np.ndarray,
    previous_card1: pd.Series,
    heldout_times: np.ndarray,
    heldout_card1: pd.Series,
    window: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Replay train, validation and held-out events without future or tied rows."""
    times = np.concatenate([previous_times, heldout_times])
    if np.any(times[1:] < times[:-1]) or previous_times[-1] >= heldout_times[0]:
        raise ValueError("Held-out offsets must strictly follow validation")
    cards = pd.concat([previous_card1, heldout_card1], ignore_index=True)
    velocity = np.searchsorted(times, times, side="left") - np.searchsorted(
        times, times - window, side="left"
    )
    reuse = _prior_counts(times, cards)
    return (
        velocity[: len(previous_times)],
        reuse[: len(previous_times)],
        velocity[len(previous_times) :],
        reuse[len(previous_times) :],
    )


def _read_history(root: Path, data: StandaloneData) -> pd.Series:
    """Read only raw card1 and alignment metadata from authorized prior splits."""
    chunks = []
    for split in ("train", "validation"):
        chunks.append(
            pl.read_parquet(
                root / f"data/splits/{split}.parquet",
                columns=["TransactionID", "TransactionDT", "card1"],
            )
        )
    history = pl.concat(chunks)
    if not np.array_equal(
        history["TransactionID"].to_numpy(), data.transaction_ids
    ) or not np.array_equal(history["TransactionDT"].to_numpy(), data.offsets):
        raise ValueError("Raw historical card1 rows differ from frozen preprocessing")
    return pd.Series(history["card1"].to_list())


def _heldout_features(
    frame: pl.DataFrame, data: StandaloneData, previous_card1: pd.Series
) -> tuple[np.ndarray, dict[str, int]]:
    """Apply frozen robust fits and notebook-equivalent strict-prior counts."""
    times = frame["TransactionDT"].to_numpy()
    prior_velocity, prior_reuse, velocity, reuse = _historical_features(
        data.offsets,
        previous_card1,
        times,
        pd.Series(frame["card1"].to_list()),
        data.manifest["window_raw_units"],
    )
    if not np.array_equal(
        prior_velocity.astype(np.float32), data.features[:, 8]
    ) or not np.array_equal(prior_reuse.astype(np.float32), data.features[:, 9]):
        raise ValueError("Frozen historical feature replay changed")
    amount = frame["TransactionAmt"].to_numpy()
    if not np.isfinite(amount).all() or np.any(amount < 0):
        raise ValueError("Held-out transaction amount is invalid")
    fits = data.manifest["robust_fits"]

    def robust(column: str) -> np.ndarray:
        values = frame[column].to_numpy()
        median, scale = fits[column]["median"], fits[column]["scale"]
        if scale <= 0 or not np.isfinite([median, scale]).all():
            raise ValueError(f"Frozen robust fit is invalid: {column}")
        return (np.where(np.isfinite(values), values, median) - median) / scale

    v13 = frame["V13"].to_numpy()
    features = np.column_stack(
        [
            np.log1p(amount),
            frame["identity_available"].cast(pl.Float64).to_numpy(),
            robust("C1"),
            robust("D1"),
            robust("V13"),
            frame["ProductCD"].fill_null("").eq("C").cast(pl.Float64).to_numpy(),
            np.isnan(v13).astype(np.float64),
            frame["DeviceType"].fill_null("").eq("mobile").cast(pl.Float64).to_numpy(),
            velocity,
            reuse,
        ]
    ).astype(np.float32)
    if (
        features.shape != (frame.height, len(FEATURES))
        or not np.isfinite(features).all()
    ):
        raise ValueError("Held-out feature dimensions or values are invalid")
    return features, {
        "prior_velocity_verified_rows": len(prior_velocity),
        "prior_card1_reuse_verified_rows": len(prior_reuse),
    }


def _typed_entities(
    frame: pl.DataFrame, data: StandaloneData, vocabularies: dict
) -> tuple[np.ndarray, dict]:
    """Look up every entity in its frozen training namespace, with -1 for absent."""
    matrix = np.full((frame.height, len(ENTITIES)), -1, dtype=np.int32)
    diagnostics = {}
    for j, kind in enumerate(ENTITIES):
        column = data.manifest["entities"][kind]
        values = pd.Series(frame[column].to_list())
        codes = pd.Index(vocabularies[kind]).get_indexer(values).astype(np.int32)
        if len(vocabularies[kind]) != data.manifest["entity_counts"][kind]:
            raise ValueError(f"Frozen typed vocabulary changed: {kind}")
        missing = frame[column].is_null().to_numpy()
        codes[missing] = -1
        matrix[:, j] = codes
        diagnostics[kind] = {
            "known": int(np.count_nonzero(codes >= 0)),
            "missing": int(np.count_nonzero(missing)),
            "unseen": int(np.count_nonzero((codes < 0) & ~missing)),
        }
    return matrix, diagnostics


def extend_temporal_index(
    data: StandaloneData,
    features: np.ndarray,
    ids: np.ndarray,
    offsets: np.ndarray,
    entity_ids: np.ndarray,
) -> StandaloneData:
    """Append later associations per entity; retain prior rows and typed indices."""
    base = len(data.offsets)
    if (
        features.shape != (len(ids), len(FEATURES))
        or entity_ids.shape != (len(ids), len(ENTITIES))
        or offsets.shape != ids.shape
        or np.any(offsets[1:] < offsets[:-1])
        or offsets[0] <= data.offsets[-1]
        or len(np.unique(np.r_[data.transaction_ids, ids])) != base + len(ids)
    ):
        raise ValueError("Held-out extension is misaligned or nonchronological")
    combined_offsets = np.r_[data.offsets, offsets]
    combined_entity_ids = np.vstack([data.entity_ids, entity_ids])
    ptrs, rows, row_times = [], [], []
    for j, kind in enumerate(ENTITIES):
        count = data.manifest["entity_counts"][kind]
        codes = entity_ids[:, j]
        if np.any((codes < -1) | (codes >= count)):
            raise ValueError(f"Held-out entity index out of bounds: {kind}")
        valid = np.flatnonzero(codes >= 0)
        ordered = valid[np.argsort(codes[valid], kind="stable")].astype(np.int32) + base
        new_counts = np.bincount(codes[valid], minlength=count)
        lengths = np.diff(data.ptr[j]) + new_counts
        new_ptr = np.r_[0, np.cumsum(lengths)].astype(np.int64)
        new_rows = np.empty(new_ptr[-1], dtype=np.int32)
        starts = np.r_[0, np.cumsum(new_counts)]
        for entity in range(count):
            boundary = new_ptr[entity]
            old = data.rows[j][data.ptr[j][entity] : data.ptr[j][entity + 1]]
            new = ordered[starts[entity] : starts[entity + 1]]
            new_rows[boundary : boundary + len(old)] = old
            new_rows[boundary + len(old) : new_ptr[entity + 1]] = new
        ptrs.append(new_ptr)
        rows.append(new_rows)
        row_times.append(combined_offsets[new_rows])
    return replace(
        data,
        features=np.vstack([data.features, features]),
        transaction_ids=np.r_[data.transaction_ids, ids],
        offsets=combined_offsets,
        entity_ids=combined_entity_ids,
        ptr=tuple(ptrs),
        rows=tuple(rows),
        row_times=tuple(row_times),
    )
