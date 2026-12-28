"""Checksummed label-free sources and opt-in live resumable graph import."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from copy import copy
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from fraud_detection.backend.graph import Neo4jGraph, projection
from fraud_detection.backend.graph_explorer import (
    GraphFilter,
    explore,
    graph_statistics,
)
from fraud_detection.backend.historical_import import (
    TrainingGraphSource,
    _neo4j_password,
    entity_key,
    import_training_graph,
    main,
    synthetic_source,
)
from fraud_detection.models.phase9a_standalone import ENTITIES
from fraud_detection.splitting.pipeline import sha256


def test_import_password_uses_environment_without_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FRAUD_NEO4J_PASSWORD", "fixture-existing-secret")

    def forbidden(prompt: str) -> str:
        pytest.fail("Configured password must not trigger a prompt")

    monkeypatch.setattr(
        "fraud_detection.backend.historical_import.getpass.getpass", forbidden
    )
    assert _neo4j_password(argparse.ArgumentParser()) == "fixture-existing-secret"


def test_import_password_prompts_securely(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FRAUD_NEO4J_PASSWORD", raising=False)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr(
        "fraud_detection.backend.historical_import.getpass.getpass",
        lambda prompt: "fixture-interactive-secret",
    )
    assert _neo4j_password(argparse.ArgumentParser()) == "fixture-interactive-secret"


def test_missing_password_fails_before_source_loading(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("FRAUD_NEO4J_PASSWORD", raising=False)
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    monkeypatch.setattr("sys.argv", ["historical_import", "--execute-full-import"])

    def forbidden(*args: object) -> None:
        pytest.fail("Missing configuration must fail before loading source artifacts")

    monkeypatch.setattr(
        "fraud_detection.backend.historical_import.TrainingGraphSource", forbidden
    )
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert "FRAUD_NEO4J_PASSWORD is not set" in message
    assert "KeyError" not in message


def _source(root: Path) -> TrainingGraphSource:
    nodes = root / "artifacts/graph/nodes"
    edges = root / "artifacts/graph/edges"
    nodes.mkdir(parents=True)
    edges.mkdir(parents=True)

    def record(path: Path) -> dict:
        return {"path": str(path.relative_to(root)), "sha256": sha256(path)}

    synthetic = synthetic_source()
    synthetic.transactions.write_parquet(nodes / "transactions.parquet")
    files = {"transactions": record(nodes / "transactions.parquet")}
    edge_files = {}
    for kind in ENTITIES:
        path = nodes / f"{kind}.parquet"
        pl.DataFrame(
            {"node_index": [0], "normalized_token": ["s:synthetic-demo"]}
        ).write_parquet(path)
        files[kind] = record(path)
        path = edges / f"{kind}.npy"
        np.save(path, synthetic.arrays[kind], allow_pickle=False)
        edge_files[kind] = record(path)
    manifest = {
        "schema_version": 1,
        "training_sha256": "a" * 64,
        "transaction_nodes": 6,
        "total_entity_nodes": 14,
        "entity_counts": {kind: {"nodes": 1} for kind in ENTITIES},
        "files": files,
    }
    (nodes / "manifest.json").write_text(json.dumps(manifest))
    edge_manifest = {
        "schema_version": 1,
        "training_sha256": "a" * 64,
        "node_manifest_sha256": sha256(nodes / "manifest.json"),
        "transaction_nodes": 6,
        "entity_nodes": 14,
        "forward_relations": 14,
        "reverse_relations": 14,
        "forward_edges": 84,
        "files": edge_files,
        "relations": {kind: {"edges_each_direction": 6} for kind in ENTITIES},
    }
    (edges / "manifest.json").write_text(json.dumps(edge_manifest))
    return TrainingGraphSource(root, 3)


def test_source_checksums_and_sample_counts(tmp_path: Path) -> None:
    source = _source(tmp_path)
    assert source.expected == {"transactions": 3, "entities": 14, "relationships": 42}
    assert all(array.shape == (2, 3) for array in source.arrays.values())
    path = tmp_path / "artifacts/graph/edges/card1.npy"
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        TrainingGraphSource(tmp_path, 3)


def test_historical_entity_keys_match_existing_online_namespace() -> None:
    row = {"TransactionID": 1, "TransactionDT": 1, **{kind: None for kind in ENTITIES}}
    row["card1"] = 1000
    result = projection(
        [row],
        [{"entity_status": {kind: "known" for kind in ENTITIES}}],
        {kind: kind for kind in ENTITIES},
    )
    assert result["associations"]["card1"][0]["entity_key"] == entity_key(
        "card1", "i:1000"
    )
    assert entity_key("card1", "i:1000") != entity_key("card2", "i:1000")


@pytest.mark.skipif(
    not os.getenv("FRAUD_TEST_NEO4J_URI"),
    reason="requires dedicated Neo4j test service",
)
def test_live_import_resumption_duplicates_and_six_modes(tmp_path: Path) -> None:
    graph = Neo4jGraph(
        os.environ["FRAUD_TEST_NEO4J_URI"],
        "neo4j",
        os.environ["FRAUD_NEO4J_PASSWORD"],
        "neo4j",
    )
    source = synthetic_source()
    checkpoint = tmp_path / "progress.json"
    try:
        first = import_training_graph(graph, source, checkpoint, batch_size=2)
        second = import_training_graph(graph, source, checkpoint, batch_size=2)
        third = import_training_graph(
            graph, source, checkpoint, batch_size=3, restart=True
        )
        assert (
            first["verified"]
            == second["verified"]
            == third["verified"]
            == source.expected
        )
        partial = copy(source)
        partial.limit = 3
        partial.full_population = False
        partial.fingerprint = hashlib.sha256(
            (source.data_fingerprint + "3").encode()
        ).hexdigest()
        partial.transactions = source.transactions.head(3)
        partial.arrays = {kind: array[:, :3] for kind, array in source.arrays.items()}
        partial.expected = {"transactions": 3, "entities": 14, "relationships": 42}
        assert (
            import_training_graph(graph, partial, tmp_path / "partial.json")["verified"]
            == partial.expected
        )
        assert (
            import_training_graph(graph, source, checkpoint)["verified"]
            == source.expected
        )
        assert graph_statistics(graph)["nodes"] >= 20
        one_hop = explore(
            graph,
            GraphFilter(
                mode="entity",
                hops=1,
                entity_key=source.entities["card1"][0]["key"],
                neighbors_per_entity=2,
            ),
        )
        assert sum(node["type"] == "txn" for node in one_hop["nodes"]) == 2
        assert {node["type"] for node in one_hop["nodes"]} == {"txn", "card1"}
        assert len(one_hop["edges"]) == 2
        by_index = explore(
            graph,
            GraphFilter(mode="entity", entity_index=0, hops=1, neighbors_per_entity=2),
        )
        assert {node["id"] for node in by_index["nodes"]} == {
            node["id"] for node in one_hop["nodes"]
        }
        with graph.driver.session(database="neo4j") as session:
            session.run(
                "MATCH (t:txn {transaction_id: $id}) "
                "SET t.isFraud=1, t.private_note='not exposed'",
                id=8_800_000_002,
            ).consume()
        inspected = explore(
            graph, GraphFilter(mode="transaction", transaction_id=8_800_000_002)
        )
        assert all(
            "isFraud" not in node and "private_note" not in node
            for node in inspected["nodes"]
        )
        for mode in (
            "global",
            "transaction",
            "fraud",
            "entity",
            "community",
            "temporal",
        ):
            result = explore(
                graph,
                GraphFilter(
                    mode=mode,
                    transaction_id=8_800_000_002,
                    entity_key=source.entities["card1"][0]["key"],
                    node_limit=20,
                    edge_limit=25,
                    neighbors_per_entity=2,
                    min_offset=1,
                    max_offset=6,
                ),
            )
            assert len(result["nodes"]) <= 20 and len(result["edges"]) <= 25
            if mode != "fraud":
                assert result["nodes"]
            else:
                assert not result[
                    "nodes"
                ]  # Historical import fabricates no review flags.
        with graph.driver.session(database="neo4j") as session:
            assert (
                session.run(
                    "MATCH (t:txn) WHERE t.training_import=$source "
                    "AND t.probability IS NOT NULL RETURN count(t) AS n",
                    source=source.data_fingerprint,
                ).single()["n"]
                == 0
            )
    finally:
        graph.close()
