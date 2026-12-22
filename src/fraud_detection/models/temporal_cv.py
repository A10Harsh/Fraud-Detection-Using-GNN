"""Leakage-controlled expanding folds within the original training split."""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from fraud_detection.features.assembly import (
    AssembledFeatures,
    ModelFeatureConfig,
    assemble_model_features,
    load_model_feature_config,
)
from fraud_detection.features.categorical import fit_categorical
from fraud_detection.features.contracts import load_contract
from fraud_detection.features.historical import _digest, load_historical_config
from fraud_detection.features.inventory import training_source
from fraud_detection.features.numerical import fit_numerical
from fraud_detection.features.preprocessing import load_preprocessing_plan
from fraud_detection.models.xgboost import XGBoostTrainingError
from fraud_detection.splitting.pipeline import sha256


@dataclass(frozen=True)
class TemporalFold:
    """One fold with its own training-fitted parameters and natural evaluation rows."""

    number: int
    train_end: int
    eval_end: int
    train_max_offset: int
    eval_min_offset: int
    train_sha256: str
    train: AssembledFeatures
    train_labels: np.ndarray
    evaluation: AssembledFeatures
    evaluation_labels: np.ndarray


def expanding_boundaries(offsets: pl.Series) -> tuple[tuple[int, int], ...]:
    """Choose 40/60/80/100% row cuts only at complete timestamp groups."""
    values = offsets.to_list()
    if (
        len(values) < 20
        or any(
            isinstance(value, bool) or not isinstance(value, int) for value in values
        )
        or any(left > right for left, right in zip(values, values[1:], strict=False))
    ):
        raise XGBoostTrainingError("Temporal folds need sorted integer raw offsets")
    group_ends = [
        index for index in range(1, len(values)) if values[index - 1] < values[index]
    ] + [len(values)]
    cuts = [
        next((end for end in group_ends if end >= len(values) * fraction), None)
        for fraction in (0.4, 0.6, 0.8)
    ]
    if any(cut is None for cut in cuts) or not (
        0 < cuts[0] < cuts[1] < cuts[2] < len(values)
    ):
        raise XGBoostTrainingError(
            "Timestamp groups do not permit three expanding folds"
        )
    result = tuple(zip(cuts, [*cuts[1:], len(values)], strict=True))
    if any(
        values[start - 1] >= values[start] or values[end - 1] >= values[end]
        for start, end in result
        if end < len(values)
    ):
        raise XGBoostTrainingError("Temporal fold boundary splits a timestamp group")
    return result


def _frame_sha256(frame: pl.DataFrame) -> str:
    output = io.BytesIO()
    frame.write_ipc(output)
    return hashlib.sha256(output.getvalue()).hexdigest()


def prepare_temporal_folds(
    root: Path,
) -> tuple[list[TemporalFold], ModelFeatureConfig, str]:
    """Refit each fold from its training prefix; reuse verified prior-only history."""
    contract_path = root / "configs/features/feature_contract.yaml"
    definitions = load_contract(contract_path)
    contract_hash = hashlib.sha256(contract_path.read_bytes()).hexdigest()
    plan = load_preprocessing_plan(
        root / "configs/features/preprocessing.yaml", definitions
    )
    spec = load_model_feature_config(
        root / "configs/features/model_features.yaml", plan
    )["xgboost_expanded"]
    history_config = load_historical_config(
        root / "configs/features/historical.yaml", plan, definitions
    )
    history_path = (
        root / "artifacts/feature_engineering/historical/historical_features.parquet"
    )
    report = json.loads((history_path.parent / "historical_metrics.json").read_text())
    source, manifest, source_hash = training_source(root)
    if (
        report["training_sha256"] != source_hash
        or report["artifact_sha256"] != sha256(history_path)
        or report["config_sha256"] != _digest(history_config)
    ):
        raise XGBoostTrainingError("Prior-only historical artifact provenance changed")
    numerical_sources = {
        plan.candidates[name].source_columns[0]
        for name in plan.numerical["models"]["xgboost"]["candidates"]
    }
    categorical_sources = set(plan.categorical["sources"])
    selected = ["TransactionID", *sorted(numerical_sources | categorical_sources)]
    frame = source.select([*selected, "TransactionDT", "isFraud"]).collect()
    if frame.height != manifest["splits"]["train"]["transaction_count"]:
        raise XGBoostTrainingError("Training row count changed before temporal CV")
    history = pl.read_parquet(history_path)
    if history.height != frame.height or not history["TransactionID"].equals(
        frame["TransactionID"]
    ):
        raise XGBoostTrainingError("Historical rows differ from training alignment")
    folds: list[TemporalFold] = []
    for number, (train_end, eval_end) in enumerate(
        expanding_boundaries(frame["TransactionDT"]), start=1
    ):
        train_raw = frame.slice(0, train_end)
        eval_raw = frame.slice(train_end, eval_end - train_end)
        train_hash = _frame_sha256(train_raw)
        numeric = fit_numerical(
            train_raw.select(sorted(numerical_sources)),
            plan,
            "xgboost",
            split="train",
            actual_sha256=train_hash,
            manifest_train_sha256=train_hash,
            contract_sha256=contract_hash,
        )
        categories = fit_categorical(
            train_raw.select(sorted(categorical_sources)),
            plan,
            split="train",
            actual_sha256=train_hash,
            manifest_train_sha256=train_hash,
            contract_sha256=contract_hash,
        )
        train_features = assemble_model_features(
            train_raw.select(selected),
            history.slice(0, train_end),
            plan,
            numeric,
            categories,
            spec,
        )
        eval_features = assemble_model_features(
            eval_raw.select(selected),
            history.slice(train_end, eval_end - train_end),
            plan,
            numeric,
            categories,
            spec,
        )
        train_labels = train_raw["isFraud"].to_numpy().astype(np.int32)
        eval_labels = eval_raw["isFraud"].to_numpy().astype(np.int32)
        if (
            train_raw["TransactionDT"][-1] >= eval_raw["TransactionDT"][0]
            or train_features.transaction_ids.n_unique() != train_end
            or eval_features.transaction_ids.n_unique() != eval_end - train_end
            or set(np.unique(train_labels)) != {0, 1}
            or set(np.unique(eval_labels)) != {0, 1}
        ):
            raise XGBoostTrainingError(
                "Temporal fold integrity or class support failed"
            )
        folds.append(
            TemporalFold(
                number,
                train_end,
                eval_end,
                int(train_raw["TransactionDT"][-1]),
                int(eval_raw["TransactionDT"][0]),
                train_hash,
                train_features,
                train_labels,
                eval_features,
                eval_labels,
            )
        )
    return folds, spec, source_hash
