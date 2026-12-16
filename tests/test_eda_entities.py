"""Synthetic entity reuse, relationship and historical availability tests."""

import polars as pl
import pytest

from fraud_detection.eda.entities import (
    entity_profile,
    frequency_band_summary,
    historical_entity_reuse,
    relationship_summary,
    sampled_subgraph,
)


def sample() -> pl.DataFrame:
    """Create shared, singleton, missing and simultaneous entity observations."""
    return pl.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4, 5, 6],
            "TransactionDT": [10, 10, 20, 30, 40, 50],
            "isFraud": [0, 1, 0, 1, 0, 0],
            "card1": [10, 10, 10, 10, 20, None],
            "addr1": [1, 1, None, 2, 2, None],
            "P_emaildomain": ["a", "a", "b", "b", None, None],
            "DeviceType": ["mobile", "mobile", None, "desktop", None, None],
        }
    )


def test_profile_reuse_labels_and_missing() -> None:
    summary, values = entity_profile(sample(), "card1", minimum_support=3)
    assert summary["valid_observations"] == 5
    assert summary["unique_entities"] == 2
    assert summary["singletons"] == 1
    assert summary["repeated_entities"] == 1
    assert summary["maximum_degree"] == 4
    shared = values.filter(pl.col("entity") == "card1:10").row(0, named=True)
    assert shared["fraud"] == 2 and shared["legitimate"] == 2
    assert shared["fraud_rate"] == 0.5
    assert shared["label_composition"] == "both"
    assert shared["supported"]


def test_degree_counts_and_frequency_bands() -> None:
    relationships, degree = relationship_summary(sample(), ["card1", "addr1"])
    assert relationships["observed_edges"].to_list() == [5, 4]
    assert relationships["reverse_edges"].to_list() == [5, 4]
    assert degree["entity_degree"].to_list() == [2, 2, 1, 2, 2, 0]
    _, values = entity_profile(sample(), "card1")
    bands = frequency_band_summary(sample(), "card1", values)
    assert bands.filter(pl.col("degree_band") == "2-4")["fraud_rate"][0] == 0.5
    assert bands.filter(pl.col("degree_band") == "missing")["transactions"][0] == 1


def test_historical_reuse_excludes_same_timestamp_and_future() -> None:
    result = historical_entity_reuse(sample(), "card1").sort("TransactionID")
    assert result["prior_count"].to_list() == [0, 0, 2, 3, 0, None]
    assert result["entity_status"].to_list() == [
        "new",
        "new",
        "previously_seen",
        "previously_seen",
        "new",
        "missing",
    ]


def test_deterministic_anonymized_subgraph() -> None:
    graph, metadata = sampled_subgraph(sample(), max_transactions=4)
    graph2, metadata2 = sampled_subgraph(sample(), max_transactions=4)
    assert metadata == metadata2
    assert sorted(graph.edges()) == sorted(graph2.edges())
    assert metadata["selected_transactions"] == 4
    assert metadata["sampled_fraud"] >= 1
    assert graph.number_of_edges() == metadata["edges"]
    assert all(not name.startswith("card1:10") for name in graph.nodes)


def test_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        entity_profile(sample(), "unknown")
    with pytest.raises(ValueError):
        entity_profile(sample().head(0), "card1")
    with pytest.raises(ValueError):
        relationship_summary(sample(), ["absent"])
    with pytest.raises(ValueError):
        historical_entity_reuse(sample(), "absent")
