"""Idempotent Neo4j projection; model computation never queries this graph."""

from __future__ import annotations

import hashlib
import json
from typing import Protocol

from neo4j import Driver, GraphDatabase, ManagedTransaction, Query, unit_of_work

from fraud_detection.models.phase9a_standalone import ENTITIES


class GraphStore(Protocol):
    def synchronize(self, payload: dict) -> None: ...
    def neighborhood(self, transaction_id: int, limit: int) -> dict: ...
    def health(self) -> bool: ...
    def close(self) -> None: ...


def projection(records: list[dict], results: list[dict], entity_columns: dict) -> dict:
    """Skip missing values; hash typed attribute values without asserting identity."""
    associations = {kind: [] for kind in ENTITIES}
    keys: dict[str, str] = {}
    for row, result in zip(records, results, strict=True):
        for kind in ENTITIES:
            value = row[entity_columns[kind]]
            if value is None:
                continue
            # The type is part of the namespace; no null/OOV shared placeholder exists.
            token = json.dumps([kind, value], separators=(",", ":"), ensure_ascii=True)
            if token not in keys:
                keys[token] = hashlib.sha256(token.encode()).hexdigest()
            associations[kind].append(
                {
                    "transaction_id": row["TransactionID"],
                    "entity_key": keys[token],
                    "lookup_status": result["entity_status"][kind],
                }
            )
    return {
        "transactions": [
            {
                "transaction_id": row["TransactionID"],
                "offset": row["TransactionDT"],
                "probability": result.get("fraud_probability"),
                "review": result.get("review_recommended"),
                "model_version": result.get("model_version"),
            }
            for row, result in zip(records, results, strict=True)
        ],
        "associations": associations,
    }


class Neo4jGraph:
    """Allowlisted labels/relation names, parameterized values and query timeouts."""

    def __init__(self, uri: str, user: str, password: str, database: str) -> None:
        self.uri = uri
        self.driver: Driver = GraphDatabase.driver(
            uri,
            auth=(user, password),
            connection_timeout=3,
            connection_acquisition_timeout=3,
            max_transaction_retry_time=3,
        )
        self.database = database

    def initialize(self) -> None:
        """Create uniqueness constraints for all 15 typed node namespaces."""
        with self.driver.session(database=self.database) as session:
            for kind in ("txn", *ENTITIES):
                key = "transaction_id" if kind == "txn" else "entity_key"
                query = (
                    f"CREATE CONSTRAINT unique_{kind} IF NOT EXISTS "
                    f"FOR (n:{kind}) REQUIRE n.{key} IS UNIQUE"
                )
                session.run(Query(query, timeout=5)).consume()
                if kind != "txn":
                    session.run(
                        Query(
                            f"CREATE CONSTRAINT training_index_{kind} IF NOT EXISTS "
                            f"FOR (n:{kind}) REQUIRE n.training_node_index IS UNIQUE",
                            timeout=5,
                        )
                    ).consume()
            for name in ("offset", "review", "probability", "training_node_index"):
                session.run(
                    Query(
                        f"CREATE INDEX txn_{name} IF NOT EXISTS "
                        f"FOR (t:txn) ON (t.{name})",
                        timeout=5,
                    )
                ).consume()

    def synchronize(self, payload: dict) -> None:
        """One Neo4j transaction projects a committed PostgreSQL scoring batch."""

        @unit_of_work(timeout=5)
        def write(tx: ManagedTransaction) -> None:
            tx.run(
                "UNWIND $rows AS row "
                "MERGE (t:txn {transaction_id: row.transaction_id}) "
                "SET t.offset = row.offset, "
                "t.probability = coalesce(row.probability, t.probability), "
                "t.review = coalesce(row.review, t.review), "
                "t.model_version = coalesce(row.model_version, t.model_version)",
                rows=payload["transactions"],
            ).consume()
            for kind in ENTITIES:
                if not payload["associations"][kind]:
                    continue
                query = (
                    "UNWIND $rows AS row "
                    "MATCH (t:txn {transaction_id: row.transaction_id}) "
                    f"MERGE (e:{kind} {{entity_key: row.entity_key}}) "
                    f"MERGE (t)-[r:has_{kind}]->(e) "
                    "SET r.lookup_status = row.lookup_status"
                )
                tx.run(query, rows=payload["associations"][kind]).consume()

        with self.driver.session(database=self.database) as session:
            session.execute_write(write)

    def neighborhood(self, transaction_id: int, limit: int) -> dict:
        """Bound every hub expansion; investigation results are not inference inputs."""
        query = Query(
            "MATCH (seed:txn {transaction_id: $id}) "
            "MATCH (seed)-[r]->(e) "
            "CALL (seed, e) { MATCH (h:txn)-->(e) WHERE h.offset < seed.offset "
            "WITH h ORDER BY h.offset DESC, h.transaction_id LIMIT $limit "
            "RETURN collect({transaction_id: h.transaction_id, "
            "offset: h.offset}) AS history } "
            "RETURN type(r) AS relation, labels(e)[0] AS entity_type, "
            "e.entity_key AS entity_key, history ORDER BY relation LIMIT 14",
            timeout=5,
        )
        with self.driver.session(database=self.database) as session:
            rows = session.run(query, id=transaction_id, limit=limit)
            return {
                "transaction_id": transaction_id,
                "neighbors": [dict(row) for row in rows],
                "limit": limit,
                "truncated_at_limit": True,
                "purpose": "shared_attribute_investigation_only",
            }

    def health(self) -> bool:
        self.driver.verify_connectivity()
        return True

    def close(self) -> None:
        self.driver.close()
