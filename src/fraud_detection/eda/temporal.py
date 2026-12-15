"""Descriptive raw-unit temporal summaries for training-only EDA."""

from __future__ import annotations

import math

import numpy as np
import polars as pl


def temporal_windows(frame: pl.DataFrame, *, width: int) -> pl.DataFrame:
    """Aggregate complete left-closed raw-time bins, including empty bins."""
    if width < 1 or frame.is_empty():
        raise ValueError("Temporal windows need positive width and nonempty data")
    required = {"TransactionDT", "isFraud", "TransactionAmt"}
    if required - set(frame.columns):
        raise ValueError(
            f"Temporal columns missing: {sorted(required - set(frame.columns))}"
        )
    time = frame["TransactionDT"].to_numpy()
    if not np.isfinite(time).all() or not np.all(time == np.floor(time)):
        raise ValueError("TransactionDT must contain finite integer raw units")
    origin = int(time.min())
    ids = ((time - origin) // width).astype(np.int64)
    indexed = frame.with_columns(pl.Series("window", ids))
    grouped = indexed.group_by("window").agg(
        pl.len().alias("transactions"),
        pl.col("isFraud").sum().alias("fraud"),
        pl.col("TransactionAmt").sum().alias("amount_total"),
        pl.col("TransactionAmt")
        .filter(pl.col("isFraud") == 1)
        .sum()
        .alias("fraud_amount"),
        pl.col("TransactionAmt").median().alias("median_amount"),
    )
    all_bins = pl.DataFrame({"window": range(int(ids.max()) + 1)})
    result = all_bins.join(grouped, on="window", how="left").sort("window")
    base = float(frame["isFraud"].sum() / frame.height)
    return result.with_columns(
        (origin + pl.col("window") * width).alias("start_raw"),
        (origin + (pl.col("window") + 1) * width).alias("end_raw"),
        pl.col("transactions").fill_null(0),
        pl.col("fraud").fill_null(0),
        pl.col("amount_total").fill_null(0),
        pl.col("fraud_amount").fill_null(0),
    ).with_columns(
        (pl.col("transactions") - pl.col("fraud")).alias("legitimate"),
        pl.when(pl.col("transactions") > 0)
        .then(pl.col("fraud") / pl.col("transactions"))
        .otherwise(None)
        .alias("fraud_rate"),
        pl.when((pl.col("transactions") > 0) & (base > 0))
        .then(pl.col("fraud") / pl.col("transactions") / base)
        .otherwise(None)
        .alias("fraud_lift"),
    )


def rolling_temporal_summary(
    windows: pl.DataFrame, frame: pl.DataFrame, *, width: int, window_bins: int
) -> pl.DataFrame:
    """Compute trailing count-weighted rates and transaction-level medians."""
    if window_bins < 1 or width < 1 or windows.is_empty():
        raise ValueError("Rolling summary needs positive widths and bins")
    origin = int(windows["start_raw"].min())
    time = frame["TransactionDT"].to_numpy()
    amount = frame["TransactionAmt"].to_numpy()
    counts = windows["transactions"].to_numpy()
    fraud = windows["fraud"].to_numpy()
    totals = windows["amount_total"].to_numpy()
    fraud_amounts = windows["fraud_amount"].to_numpy()
    rows = []
    for index in range(windows.height):
        low = max(0, index - window_bins + 1)
        n = int(counts[low : index + 1].sum())
        fraud_n = int(fraud[low : index + 1].sum())
        mask = (time >= origin + low * width) & (time < origin + (index + 1) * width)
        rows.append(
            {
                "window": index,
                "rolling_bins": index - low + 1,
                "rolling_transactions": n,
                "rolling_fraud": fraud_n,
                "rolling_fraud_rate": fraud_n / n if n else None,
                "rolling_mean_amount": float(totals[low : index + 1].sum() / n)
                if n
                else None,
                "rolling_median_amount": float(np.median(amount[mask])) if n else None,
                "rolling_fraud_amount": float(fraud_amounts[low : index + 1].sum()),
            }
        )
    return pl.DataFrame(rows)


def time_structure(frame: pl.DataFrame) -> dict[str, float | int]:
    """Summarize unique timestamps, ties and gaps in raw units."""
    if frame.is_empty():
        raise ValueError("Time structure needs nonempty data")
    times = np.sort(frame["TransactionDT"].to_numpy())
    unique, counts = np.unique(times, return_counts=True)
    gaps = np.diff(unique)
    return {
        "earliest_raw": int(unique[0]),
        "latest_raw": int(unique[-1]),
        "unique_timestamps": int(unique.size),
        "timestamps_with_ties": int((counts > 1).sum()),
        "transactions_at_tied_timestamps": int(counts[counts > 1].sum()),
        "maximum_same_timestamp": int(counts.max()),
        "median_unique_gap_raw": float(np.median(gaps)) if gaps.size else 0.0,
        "p95_unique_gap_raw": float(np.percentile(gaps, 95)) if gaps.size else 0.0,
        "maximum_unique_gap_raw": int(gaps.max()) if gaps.size else 0,
    }


def lag_autocorrelation(values: np.ndarray, *, lag: int) -> float | None:
    """Return descriptive Pearson autocorrelation for a complete window series."""
    series = np.asarray(values, dtype=float)
    if lag < 1 or series.ndim != 1 or series.size <= lag:
        raise ValueError("Autocorrelation needs a valid positive lag")
    left, right = series[:-lag], series[lag:]
    valid = np.isfinite(left) & np.isfinite(right)
    if valid.sum() < 3 or np.std(left[valid]) == 0 or np.std(right[valid]) == 0:
        return None
    return float(np.corrcoef(left[valid], right[valid])[0, 1])


def chronological_periods(frame: pl.DataFrame, *, periods: int = 4) -> pl.DataFrame:
    """Compare equal-duration raw-time periods across training only."""
    if periods < 2 or frame.is_empty():
        raise ValueError("Periods need at least two intervals and nonempty data")
    low = int(frame["TransactionDT"].min())
    high = int(frame["TransactionDT"].max())
    width = max(1, math.ceil((high - low + 1) / periods))
    indexed = frame.with_columns(
        ((pl.col("TransactionDT") - low) // width).clip(0, periods - 1).alias("period")
    )
    grouped = indexed.group_by("period").agg(
        pl.len().alias("transactions"),
        pl.col("isFraud").sum().alias("fraud"),
        pl.col("TransactionAmt").median().alias("median_amount"),
        pl.col("TransactionAmt").quantile(0.95).alias("p95_amount"),
        pl.col("addr1").is_null().sum().alias("addr1_missing"),
        (pl.col("ProductCD") == "C").sum().alias("product_c"),
        pl.col("C1").median().alias("median_c1"),
    )
    return (
        pl.DataFrame({"period": range(periods)})
        .join(grouped, on="period", how="left")
        .sort("period")
        .with_columns(
            (low + pl.col("period") * width).alias("start_raw"),
            (low + (pl.col("period") + 1) * width).alias("end_raw"),
            (pl.col("fraud") / pl.col("transactions")).alias("fraud_rate"),
            (pl.col("addr1_missing") / pl.col("transactions")).alias(
                "addr1_missing_rate"
            ),
            (pl.col("product_c") / pl.col("transactions")).alias("product_c_share"),
        )
    )
