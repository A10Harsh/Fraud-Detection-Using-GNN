"""Train-fitted population drift summaries without validation-target exploration."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance


def psi_from_counts(
    train_counts: Sequence[int],
    validation_counts: Sequence[int],
    *,
    smoothing: float = 0.5,
) -> float:
    """Calculate PSI with symmetric additive-count smoothing."""
    train = np.asarray(train_counts, dtype=float)
    validation = np.asarray(validation_counts, dtype=float)
    if (
        train.ndim != 1
        or validation.shape != train.shape
        or train.size < 2
        or np.any(train < 0)
        or np.any(validation < 0)
        or not np.isfinite(train).all()
        or not np.isfinite(validation).all()
        or train.sum() <= 0
        or validation.sum() <= 0
        or smoothing <= 0
    ):
        raise ValueError(
            "PSI needs equal nonempty count vectors and positive smoothing"
        )
    p = (train + smoothing) / (train.sum() + smoothing * train.size)
    q = (validation + smoothing) / (validation.sum() + smoothing * validation.size)
    return float(np.sum((q - p) * np.log(q / p)))


def numerical_drift(
    train: Sequence[float | None],
    validation: Sequence[float | None],
    *,
    feature: str,
    quantile_bins: int = 10,
    smoothing: float = 0.5,
) -> tuple[dict[str, float | int | str | None], pl.DataFrame]:
    """Apply training quantile cuts to both populations with edge and missing bins."""
    first = np.asarray(train, dtype=float)
    second = np.asarray(validation, dtype=float)
    if first.ndim != 1 or second.ndim != 1 or not first.size or not second.size:
        raise ValueError("Numerical drift needs two nonempty vectors")
    if quantile_bins < 2:
        raise ValueError("At least two quantile bins are required")
    first_valid, second_valid = first[np.isfinite(first)], second[np.isfinite(second)]
    if not first_valid.size:
        raise ValueError(f"Training feature {feature} has no finite observations")
    cuts = np.unique(np.quantile(first_valid, np.linspace(0, 1, quantile_bins + 1)))
    missing_index = 3 if cuts.size == 1 else cuts.size + 1

    def assign(values: np.ndarray) -> np.ndarray:
        indices = np.full(values.size, missing_index, dtype=np.int64)
        finite = np.isfinite(values)
        observed = values[finite]
        if cuts.size == 1:
            bins = np.where(observed < cuts[0], 0, np.where(observed > cuts[0], 2, 1))
        else:
            bins = np.searchsorted(cuts[:-1], observed, side="right")
            bins = np.where(observed > cuts[-1], cuts.size, bins)
        indices[finite] = bins
        return indices

    first_counts = np.bincount(assign(first), minlength=missing_index + 1)
    second_counts = np.bincount(assign(second), minlength=missing_index + 1)
    names = ["underflow"] + [f"train_interval_{i}" for i in range(1, cuts.size)]
    if cuts.size == 1:
        names += ["train_constant"]
    names += ["overflow", "missing_or_nonfinite"]
    # The constant case has exactly one interior bin, not two.
    if cuts.size == 1:
        names = ["underflow", "train_constant", "overflow", "missing_or_nonfinite"]
    assert len(names) == first_counts.size
    lower = [None] + [float(x) for x in cuts[:-1]] + [float(cuts[-1]), None]
    upper = [float(cuts[0])] + [float(x) for x in cuts[1:]] + [None, None]
    if cuts.size == 1:
        lower = [None, float(cuts[0]), float(cuts[0]), None]
        upper = [float(cuts[0]), float(cuts[0]), None, None]
    bin_table = pl.DataFrame(
        {
            "feature": [feature] * len(names),
            "bin": names,
            "train_lower_raw": lower,
            "train_upper_raw": upper,
            "train_count": first_counts,
            "validation_count": second_counts,
        }
    )
    distance = (
        float(wasserstein_distance(first_valid, second_valid))
        if second_valid.size
        else None
    )
    iqr = float(np.quantile(first_valid, 0.75) - np.quantile(first_valid, 0.25))
    scale_kind = "train_iqr" if iqr > 0 else "train_std"
    scale = iqr if iqr > 0 else float(np.std(first_valid))
    if scale == 0:
        scale_kind = "undefined_constant"
    psi = psi_from_counts(first_counts, second_counts, smoothing=smoothing)
    severity = (
        "substantial"
        if psi >= 0.25
        else "moderate"
        if psi >= 0.10
        else "relatively_stable"
    )
    result: dict[str, float | int | str | None] = {
        "feature": feature,
        "feature_type": "numerical",
        "train_n": first.size,
        "validation_n": second.size,
        "train_valid_n": first_valid.size,
        "validation_valid_n": second_valid.size,
        "train_missing_pct": 100 * (1 - first_valid.size / first.size),
        "validation_missing_pct": 100 * (1 - second_valid.size / second.size),
        "missing_change_pp": 100
        * (first_valid.size / first.size - second_valid.size / second.size),
        "train_mean": float(np.mean(first_valid)),
        "validation_mean": float(np.mean(second_valid)) if second_valid.size else None,
        "train_median": float(np.median(first_valid)),
        "validation_median": float(np.median(second_valid))
        if second_valid.size
        else None,
        "train_p05": float(np.quantile(first_valid, 0.05)),
        "validation_p05": float(np.quantile(second_valid, 0.05))
        if second_valid.size
        else None,
        "train_p95": float(np.quantile(first_valid, 0.95)),
        "validation_p95": float(np.quantile(second_valid, 0.95))
        if second_valid.size
        else None,
        "psi": psi,
        "effective_finite_cuts": int(cuts.size),
        "effective_bins_including_missing": int(first_counts.size),
        "wasserstein": distance,
        "train_scale": scale if scale > 0 else None,
        "scale_kind": scale_kind,
        "normalized_wasserstein": distance / scale
        if distance is not None and scale > 0
        else None,
        "drift_severity": severity,
        "limitations": (
            "Training quantile cuts; PSI smoothing 0.5; missing and infinities "
            "pooled; raw Wasserstein is scale-dependent"
        ),
    }
    return result, bin_table


def jensen_shannon_divergence(
    first_counts: Sequence[int], second_counts: Sequence[int]
) -> float:
    """Return base-2 JS divergence in [0,1], not its square-root distance."""
    first, second = (
        np.asarray(first_counts, dtype=float),
        np.asarray(second_counts, dtype=float),
    )
    if (
        first.ndim != 1
        or first.shape != second.shape
        or not first.size
        or first.sum() <= 0
        or second.sum() <= 0
        or np.any(first < 0)
        or np.any(second < 0)
    ):
        raise ValueError("JS divergence requires aligned nonnegative count vectors")
    return float(jensenshannon(first, second, base=2) ** 2)


def categorical_drift(
    train: Sequence[str | None],
    validation: Sequence[str | None],
    *,
    feature: str,
    minimum_support: int = 200,
) -> tuple[dict[str, float | int | str], pl.DataFrame]:
    """Align train-fitted supported, rare, unknown and missing categories."""
    if not train or not validation or minimum_support < 1:
        raise ValueError("Categorical drift needs nonempty populations and support")
    from collections import Counter

    train_raw = [None if value is None else str(value) for value in train]
    validation_raw = [None if value is None else str(value) for value in validation]
    train_counts = Counter(value for value in train_raw if value is not None)
    train_vocab = set(train_counts)
    supported = {key for key, count in train_counts.items() if count >= minimum_support}
    validation_vocab = {value for value in validation_raw if value is not None}

    def map_train(value: str | None) -> str:
        return (
            "<MISSING>" if value is None else value if value in supported else "<RARE>"
        )

    def map_validation(value: str | None) -> str:
        if value is None:
            return "<MISSING>"
        if value not in train_vocab:
            return "<UNKNOWN>"
        return value if value in supported else "<RARE>"

    grouped_train = Counter(map_train(value) for value in train_raw)
    grouped_validation = Counter(map_validation(value) for value in validation_raw)
    keys = sorted(supported) + ["<RARE>", "<UNKNOWN>", "<MISSING>"]
    counts_train = [grouped_train.get(key, 0) for key in keys]
    counts_validation = [grouped_validation.get(key, 0) for key in keys]
    table = pl.DataFrame(
        {
            "feature": [feature] * len(keys),
            "category": keys,
            "train_count": counts_train,
            "validation_count": counts_validation,
            "train_share": [count / len(train_raw) for count in counts_train],
            "validation_share": [
                count / len(validation_raw) for count in counts_validation
            ],
        }
    ).with_columns(
        (pl.col("validation_share") - pl.col("train_share")).alias("share_change")
    )
    unseen_count = sum(
        value is not None and value not in train_vocab for value in validation_raw
    )
    validation_observed = sum(value is not None for value in validation_raw)
    result: dict[str, float | int | str] = {
        "feature": feature,
        "feature_type": "categorical",
        "train_n": len(train_raw),
        "validation_n": len(validation_raw),
        "train_missing_pct": 100
        * sum(value is None for value in train_raw)
        / len(train_raw),
        "validation_missing_pct": 100
        * sum(value is None for value in validation_raw)
        / len(validation_raw),
        "new_categories": len(validation_vocab - train_vocab),
        "absent_train_categories": len(train_vocab - validation_vocab),
        "rare_train_categories": len(train_vocab - supported),
        "rare_train_share": grouped_train.get("<RARE>", 0) / len(train_raw),
        "unseen_validation_count": unseen_count,
        "unseen_validation_rate_observed": unseen_count / validation_observed
        if validation_observed
        else 0.0,
        "js_divergence_base2": jensen_shannon_divergence(
            counts_train, counts_validation
        ),
        "limitations": (
            "Train-only 200-support grouping; unknown kept separate; "
            "base-2 JS divergence not distance"
        ),
    }
    return result, table


def missingness_drift(train: pl.DataFrame, validation: pl.DataFrame) -> pl.DataFrame:
    """Align existing feature missingness profiles without target testing."""
    return (
        train.select("feature", pl.col("missing_pct").alias("train_missing_pct"))
        .join(
            validation.select(
                "feature", pl.col("missing_pct").alias("validation_missing_pct")
            ),
            on="feature",
            how="inner",
        )
        .with_columns(
            (pl.col("validation_missing_pct") - pl.col("train_missing_pct")).alias(
                "missing_change_pp"
            )
        )
    )


def unseen_entities(
    train: pl.DataFrame, validation: pl.DataFrame, fields: Sequence[str]
) -> tuple[pl.DataFrame, dict[str, int | float]]:
    """Compare validation values against per-type train-only vocabularies."""
    if not fields or any(
        field not in train.columns or field not in validation.columns
        for field in fields
    ):
        raise ValueError("Entity fields must exist in both populations")
    any_unseen = np.zeros(validation.height, dtype=bool)
    any_seen = np.zeros(validation.height, dtype=bool)
    rows = []
    for field in fields:
        known = set(train[field].drop_nulls().cast(pl.String).to_list())
        values = validation[field].cast(pl.String).to_list()
        missing = np.asarray([value is None for value in values])
        unseen = np.asarray(
            [value is not None and value not in known for value in values]
        )
        seen = ~missing & ~unseen
        any_unseen |= unseen
        any_seen |= seen
        new_values = {value for value, flag in zip(values, unseen, strict=True) if flag}
        rows.append(
            {
                "feature": field,
                "train_entities": len(known),
                "validation_seen_transactions": int(seen.sum()),
                "validation_unseen_transactions": int(unseen.sum()),
                "validation_missing_transactions": int(missing.sum()),
                "new_typed_entities": len(new_values),
                "unseen_rate_observed": float(unseen.sum() / (~missing).sum())
                if (~missing).sum()
                else 0.0,
            }
        )
    overall = {
        "validation_transactions": validation.height,
        "transactions_with_any_unseen": int(any_unseen.sum()),
        "transactions_without_seen_entity_context": int((~any_seen).sum()),
        "any_unseen_share": float(any_unseen.mean()),
    }
    return pl.DataFrame(rows), overall
