"""Optional live Neo4j verification; no production graph or private dataset required."""

from __future__ import annotations

import os
import uuid

import pytest

from fraud_detection.backend.graph import Neo4jGraph
from fraud_detection.models.phase9a_standalone import ENTITIES


@pytest.mark.skipif(
    not os.getenv("FRAUD_TEST_NEO4J_URI"),
    reason="requires local Neo4j 5.26+ test service",
)
def test_live_neo4j_idempotency_and_strict_prior_neighborhood() -> None:
    graph = Neo4jGraph(
        os.environ["FRAUD_TEST_NEO4J_URI"],
        os.getenv("FRAUD_NEO4J_USER", "neo4j"),
        os.environ["FRAUD_NEO4J_PASSWORD"],
        os.getenv("FRAUD_NEO4J_DATABASE", "neo4j"),
    )
    start = 9_000_000_000 + int(uuid.uuid4().hex[:8], 16)
    key = uuid.uuid4().hex
    payload = {
        "transactions": [
            {"transaction_id": start, "offset": 10},
            {"transaction_id": start + 1, "offset": 20},
            {"transaction_id": start + 2, "offset": 20},
            {"transaction_id": start + 3, "offset": 30},
        ],
        "associations": {kind: [] for kind in ENTITIES},
    }
    payload["associations"]["card1"] = [
        {
            "transaction_id": row["transaction_id"],
            "entity_key": key,
            "lookup_status": "known",
        }
        for row in payload["transactions"]
    ]
    try:
        graph.initialize()
        graph.synchronize(payload)
        graph.synchronize(payload)
        result = graph.neighborhood(start + 1, 2)
        assert len(result["neighbors"]) == 1
        assert result["neighbors"][0]["history"] == [
            {"transaction_id": start, "offset": 10}
        ]
        with graph.driver.session(database=graph.database) as session:
            count = session.run(
                "MATCH (t:txn)-[r:has_card1]->(e:card1 {entity_key: $key}) "
                "RETURN count(r) AS n",
                key=key,
            ).single()["n"]
            assert count == 4
    finally:
        with graph.driver.session(database=graph.database) as session:
            session.run(
                "MATCH (e:card1 {entity_key: $key})<--(t:txn) DETACH DELETE t", key=key
            ).consume()
            session.run(
                "MATCH (e:card1 {entity_key: $key}) DELETE e", key=key
            ).consume()
        graph.close()
