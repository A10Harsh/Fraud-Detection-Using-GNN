"""Training-only entity reuse and preliminary heterogeneous graph summaries."""

from __future__ import annotations

from collections.abc import Sequence

import networkx as nx
import numpy as np
import polars as pl


def entity_profile(
    frame: pl.DataFrame, column: str, *, minimum_support: int = 200
) -> tuple[dict[str, float | int | str], pl.DataFrame]:
    """Profile observed values without creating an entity for missing values."""
    if frame.is_empty() or column not in frame.columns or minimum_support < 1:
        raise ValueError(
            "Entity profile needs data, a valid field and positive support"
        )
    baseline = float(frame["isFraud"].sum() / frame.height)
    observed = frame.filter(pl.col(column).is_not_null()).select(
        pl.concat_str(pl.lit(column + ":"), pl.col(column).cast(pl.String)).alias(
            "entity"
        ),
        "isFraud",
        "TransactionDT",
    )
    values = (
        observed.group_by("entity")
        .agg(
            pl.len().alias("transactions"),
            pl.col("isFraud").sum().alias("fraud"),
            pl.col("TransactionDT").min().alias("first_raw"),
            pl.col("TransactionDT").max().alias("last_raw"),
        )
        .with_columns(
            (pl.col("transactions") - pl.col("fraud")).alias("legitimate"),
            (pl.col("fraud") / pl.col("transactions")).alias("fraud_rate"),
            (pl.col("transactions") >= minimum_support).alias("supported"),
        )
        .with_columns(
            (pl.col("fraud_rate") / baseline if baseline else pl.lit(None)).alias(
                "fraud_lift"
            ),
            (
                pl.col("fraud") / int(frame["isFraud"].sum())
                if int(frame["isFraud"].sum())
                else pl.lit(0.0)
            ).alias("fraud_contribution"),
            pl.when(pl.col("fraud") == 0)
            .then(pl.lit("legitimate_only"))
            .when(pl.col("legitimate") == 0)
            .then(pl.lit("fraud_only"))
            .otherwise(pl.lit("both"))
            .alias("label_composition"),
        )
        .sort("transactions", descending=True)
    )
    degrees = values["transactions"].to_numpy() if values.height else np.array([])
    summary: dict[str, float | int | str] = {
        "feature": column,
        "valid_observations": observed.height,
        "missing_pct": 100 * (1 - observed.height / frame.height),
        "unique_entities": values.height,
        "singletons": int((degrees == 1).sum()),
        "repeated_entities": int((degrees > 1).sum()),
        "singleton_share": float((degrees == 1).mean()) if degrees.size else 0.0,
        "repeated_share": float((degrees > 1).mean()) if degrees.size else 0.0,
        "mean_degree": float(degrees.mean()) if degrees.size else 0.0,
        "median_degree": float(np.median(degrees)) if degrees.size else 0.0,
        "p95_degree": float(np.percentile(degrees, 95)) if degrees.size else 0.0,
        "p99_degree": float(np.percentile(degrees, 99)) if degrees.size else 0.0,
        "maximum_degree": int(degrees.max()) if degrees.size else 0,
        "supported_entities": int(values["supported"].sum()) if values.height else 0,
        "both_class_entities": values.filter(
            pl.col("label_composition") == "both"
        ).height,
        "fraud_only_entities": values.filter(
            pl.col("label_composition") == "fraud_only"
        ).height,
        "legitimate_only_entities": values.filter(
            pl.col("label_composition") == "legitimate_only"
        ).height,
        "top_1pct_exposure": float(
            np.sort(degrees)[-max(1, int(np.ceil(0.01 * degrees.size))) :].sum()
            / observed.height
        )
        if observed.height
        else 0.0,
    }
    return summary, values


def relationship_summary(
    frame: pl.DataFrame, columns: Sequence[str]
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Estimate directed edge counts and transaction degrees under null-skip policy."""
    if not columns or any(name not in frame.columns for name in columns):
        raise ValueError("Relationship fields must exist")
    degree = frame.select(
        "TransactionID",
        pl.sum_horizontal(
            *[pl.col(name).is_not_null().cast(pl.Int8) for name in columns]
        ).alias("entity_degree"),
    )
    rows = [
        {
            "feature": name,
            "observed_edges": int(frame[name].is_not_null().sum()),
            "reverse_edges": int(frame[name].is_not_null().sum()),
            "unique_entities": int(
                frame[name].n_unique() - int(frame[name].null_count() > 0)
            ),
        }
        for name in columns
    ]
    return pl.DataFrame(rows), degree


def frequency_band_summary(
    frame: pl.DataFrame, column: str, values: pl.DataFrame
) -> pl.DataFrame:
    """Compare fraud prevalence by full-training entity-degree bands for EDA only."""
    joined = frame.select(
        pl.concat_str(pl.lit(column + ":"), pl.col(column).cast(pl.String)).alias(
            "entity"
        ),
        "isFraud",
    ).join(values.select("entity", "transactions"), on="entity", how="left")
    bands = (
        joined.with_columns(
            pl.when(pl.col("entity").is_null())
            .then(pl.lit("missing"))
            .when(pl.col("transactions") == 1)
            .then(pl.lit("1"))
            .when(pl.col("transactions") < 5)
            .then(pl.lit("2-4"))
            .when(pl.col("transactions") < 20)
            .then(pl.lit("5-19"))
            .when(pl.col("transactions") < 200)
            .then(pl.lit("20-199"))
            .otherwise(pl.lit("200+"))
            .alias("degree_band")
        )
        .group_by("degree_band")
        .agg(pl.len().alias("transactions"), pl.col("isFraud").sum().alias("fraud"))
        .with_columns((pl.col("fraud") / pl.col("transactions")).alias("fraud_rate"))
    )
    return bands.with_columns(pl.lit(column).alias("feature")).select(
        "feature", pl.all().exclude("feature")
    )


def historical_entity_reuse(frame: pl.DataFrame, column: str) -> pl.DataFrame:
    """Count only strictly earlier observations of each nonmissing entity value."""
    if column not in frame.columns:
        raise ValueError(f"Unknown entity field: {column}")
    selected = frame.select(
        "TransactionID",
        "TransactionDT",
        pl.col(column).cast(pl.String).alias("entity"),
    )
    groups = (
        selected.filter(pl.col("entity").is_not_null())
        .group_by("entity", "TransactionDT")
        .agg(pl.len().alias("at_timestamp"))
        .sort("entity", "TransactionDT")
        .with_columns(
            (
                pl.col("at_timestamp").cum_sum().over("entity") - pl.col("at_timestamp")
            ).alias("prior_count")
        )
    )
    return selected.join(
        groups, on=["entity", "TransactionDT"], how="left"
    ).with_columns(
        pl.when(pl.col("entity").is_null())
        .then(pl.lit("missing"))
        .when(pl.col("prior_count") == 0)
        .then(pl.lit("new"))
        .otherwise(pl.lit("previously_seen"))
        .alias("entity_status")
    )


def sampled_subgraph(
    frame: pl.DataFrame,
    *,
    shared_field: str = "card1",
    other_fields: Sequence[str] = ("addr1", "P_emaildomain", "DeviceType"),
    max_transactions: int = 12,
    seed: int = 42,
) -> tuple[nx.Graph, dict[str, int | str]]:
    """Sample an anonymized mixed-label shared-value transaction subgraph."""
    if max_transactions < 2 or shared_field not in frame.columns:
        raise ValueError("Subgraph needs a valid shared field and at least two rows")
    groups = (
        frame.filter(pl.col(shared_field).is_not_null())
        .group_by(shared_field)
        .agg(pl.len().alias("n"), pl.col("isFraud").sum().alias("fraud"))
        .filter(
            (pl.col("fraud") > 0) & (pl.col("fraud") < pl.col("n")) & (pl.col("n") >= 4)
        )
        .sort("n", shared_field)
    )
    if groups.is_empty():
        raise ValueError("No mixed-label shared value available for subgraph")
    chosen = groups[shared_field][0]
    selected = (
        frame.filter(pl.col(shared_field) == chosen)
        .with_columns(pl.col("TransactionID").hash(seed=seed).alias("hash"))
        .sort("hash", "TransactionID")
    )
    fraud = selected.filter(pl.col("isFraud") == 1).head(1)
    legitimate = selected.filter(pl.col("isFraud") == 0).head(1)
    chosen_ids = pl.concat([fraud, legitimate])["TransactionID"].to_list()
    rest = selected.filter(~pl.col("TransactionID").is_in(chosen_ids))
    sample = pl.concat([fraud, legitimate, rest.head(max_transactions - 2)])
    graph = nx.Graph()
    entity_names: dict[tuple[str, str], str] = {}
    for index, row in enumerate(sample.to_dicts(), start=1):
        transaction = f"T{index}"
        graph.add_node(transaction, kind="transaction", fraud=int(row["isFraud"]))
        for field in (shared_field, *other_fields):
            value = row.get(field)
            if value is None:
                continue
            key = (field, str(value))
            if key not in entity_names:
                next_index = (
                    sum(name.startswith(field + ":") for name in entity_names.values())
                    + 1
                )
                entity_names[key] = f"{field}:{next_index}"
            alias = entity_names[key]
            graph.add_node(alias, kind="entity", entity_type=field)
            graph.add_edge(transaction, alias, relation=field)
    return graph, {
        "selected_transactions": sample.height,
        "sampled_fraud": int(sample["isFraud"].sum()),
        "entity_nodes": graph.number_of_nodes() - sample.height,
        "edges": graph.number_of_edges(),
        "seed": seed,
        "shared_field": shared_field,
    }
