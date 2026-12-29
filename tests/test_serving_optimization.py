"""Bulk persistence, bounded outbox delivery and worker wake/retry semantics."""

from __future__ import annotations

import asyncio
import os
from threading import Event
from unittest.mock import MagicMock

import pytest
from sqlalchemy import event, func, select
from sqlalchemy.orm import Session

from fraud_detection.backend import outbox, runtime
from fraud_detection.backend.config import Settings
from fraud_detection.backend.graph import Neo4jGraph
from fraud_detection.backend.tables import GraphOutbox, Prediction, Transaction
from fraud_detection.models.phase9a_standalone import ENTITIES
from test_backend import Database, MemoryGraph, record, service

pytest_plugins = ["test_backend"]


def test_bulk_request_inserts_once_per_table_and_recovers(database: Database) -> None:
    current = service(database)
    statements: list[str] = []

    def observe(
        connection: object,
        cursor: object,
        statement: str,
        parameters: object,
        context: object,
        executemany: bool,
    ) -> None:
        statements.append(statement)

    event.listen(database.writer, "before_cursor_execute", observe)
    records = [record(identifier, 3) for identifier in range(3, 259)]
    try:
        expected = current.predict("bulk", records)
    finally:
        event.remove(database.writer, "before_cursor_execute", observe)
    for table in ("serving_transactions", "serving_predictions"):
        assert sum(sql.startswith("INSERT INTO " + table) for sql in statements) == 1
    assert current.projection_requested.is_set()
    with database.read_session() as session:
        rows = session.scalars(select(Transaction).order_by(Transaction.position)).all()
        assert [row.position for row in rows] == list(range(256))
        assert all(row.received_at is not None for row in rows)
        assert session.scalar(select(func.count()).select_from(Prediction)) == 256
    recovered = service(database)
    assert recovered.predict("bulk", records) == expected
    assert recovered.analytics()["transactions"] == 256


def test_bounded_outbox_groups_and_legacy_upgrade(
    database: Database,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    current = service(database)
    for identifier in range(3, 8):
        current.predict(str(identifier), [record(identifier, identifier)])
    with database.read_session() as session, session.begin():
        first = session.scalar(select(GraphOutbox).order_by(GraphOutbox.batch_id))
        first.payload = {
            **first.payload,
            "transactions": [
                {key: value for key, value in item.items() if key != "probability"}
                for item in first.payload["transactions"]
            ],
        }
    monkeypatch.setattr(outbox, "MAX_PROJECTION_TRANSACTIONS", 2)
    graph = MemoryGraph()
    original = graph.synchronize
    sizes = []

    def deliver(payload: dict) -> None:
        assert all("probability" in item for item in payload["transactions"])
        sizes.append(len(payload["transactions"]))
        original(payload)

    monkeypatch.setattr(graph, "synchronize", deliver)
    assert outbox.synchronize_pending(database, graph, limit=3) == 3
    assert outbox.synchronize_pending(database, graph) == 2
    assert sizes == [2, 1, 2]
    assert sorted(graph.nodes) == list(range(3, 8))
    with database.read_session() as session:
        assert all(
            row.attempts == 1 and row.synchronized_at is not None
            for row in session.scalars(select(GraphOutbox))
        )


def test_graph_success_sql_failure_replays_complete_merged_group(
    database: Database,
) -> None:
    current = service(database)
    for identifier in range(3, 6):
        current.predict(str(identifier), [record(identifier, identifier)])
    graph = MemoryGraph()

    def fail_ack(session: Session) -> None:
        if any(isinstance(row, GraphOutbox) for row in session.dirty):
            raise RuntimeError("synthetic SQL acknowledgment failure")

    event.listen(Session, "before_commit", fail_ack)
    try:
        with pytest.raises(RuntimeError, match="acknowledgment"):
            outbox.synchronize_pending(database, graph)
    finally:
        event.remove(Session, "before_commit", fail_ack)
    assert graph.deliveries == 1 and len(graph.nodes) == 3
    with database.read_session() as session:
        assert all(
            row.synchronized_at is None for row in session.scalars(select(GraphOutbox))
        )
    assert outbox.synchronize_pending(database, graph) == 3
    assert graph.deliveries == 2 and len(graph.nodes) == 3
    assert outbox.synchronize_pending(database, graph) == 0


def test_graph_failure_keeps_entire_group_pending(database: Database) -> None:
    current = service(database)
    for identifier in range(3, 6):
        current.predict(str(identifier), [record(identifier, identifier)])
    graph = MemoryGraph()
    graph.fail = True
    with pytest.raises(RuntimeError, match="deferred"):
        outbox.synchronize_pending(database, graph, raise_on_failure=True)
    with database.read_session() as session:
        assert all(
            row.attempts == 1 and row.synchronized_at is None
            for row in session.scalars(select(GraphOutbox))
        )
    graph.fail = False
    assert outbox.synchronize_pending(database, graph) == 3
    assert len(graph.nodes) == 3


def test_neo4j_skips_empty_association_queries() -> None:
    graph = Neo4jGraph.__new__(Neo4jGraph)
    graph.database = "neo4j"
    graph.driver = MagicMock()
    transaction = MagicMock()
    session = graph.driver.session.return_value.__enter__.return_value
    session.execute_write.side_effect = lambda write: write(transaction)
    payload = {
        "transactions": [{"transaction_id": 1, "offset": 3}],
        "associations": {kind: [] for kind in ENTITIES},
    }
    payload["associations"]["card1"] = [
        {"transaction_id": 1, "entity_key": "key", "lookup_status": "known"}
    ]
    graph.synchronize(payload)
    assert transaction.run.call_count == 2
    assert "UNWIND" in transaction.run.call_args_list[0].args[0]


def test_worker_drains_without_sleep_and_wakes_on_commit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        requested = Event()
        observed = Event()
        calls = []
        current = MagicMock()
        current.projection_requested = requested
        context = runtime.Runtime(
            current,
            MemoryGraph(),
            Settings(database_url="test", api_key="test", sync_interval_seconds=60),
        )
        stop = asyncio.Event()

        def deliver(*args: object, **kwargs: object) -> int:
            calls.append(1)
            if len(calls) == 1:
                return 10
            observed.set()
            return 0

        monkeypatch.setattr(runtime, "synchronize_pending", deliver)
        task = asyncio.create_task(runtime.projection_worker(context, stop))
        try:
            assert await asyncio.to_thread(observed.wait, 2)
            assert len(calls) == 2
            observed.clear()
            requested.set()
            assert await asyncio.to_thread(observed.wait, 2)
            assert len(calls) >= 3
        finally:
            stop.set()
            requested.set()
            await asyncio.wait_for(task, 2)

    asyncio.run(scenario())


def test_worker_failure_backs_off_despite_commit_notifications(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        requested = Event()
        failed = Event()
        calls = []
        current = MagicMock()
        current.projection_requested = requested
        context = runtime.Runtime(
            current,
            MemoryGraph(),
            Settings(database_url="test", api_key="test", sync_interval_seconds=60),
        )
        stop = asyncio.Event()

        def deliver(*args: object, **kwargs: object) -> int:
            calls.append(1)
            failed.set()
            requested.set()
            raise RuntimeError("outage")

        monkeypatch.setattr(runtime, "synchronize_pending", deliver)
        task = asyncio.create_task(runtime.projection_worker(context, stop))
        assert await asyncio.to_thread(failed.wait, 2)
        await asyncio.sleep(0.02)
        stop.set()
        await asyncio.wait_for(task, 2)
        assert len(calls) == 1

    asyncio.run(scenario())


@pytest.mark.skipif(
    not os.getenv("FRAUD_TEST_NEO4J_URI") or not os.getenv("FRAUD_TEST_DATABASE_URL"),
    reason="requires isolated PostgreSQL and Neo4j",
)
def test_live_merged_projection_replay_and_unique_index(database: Database) -> None:
    import uuid

    current = service(database)
    first = 9_000_000_000 + int(uuid.uuid4().hex[:8], 16)
    identifiers = list(range(first, first + 6))
    graph = Neo4jGraph(
        os.environ["FRAUD_TEST_NEO4J_URI"],
        "neo4j",
        os.environ["FRAUD_NEO4J_PASSWORD"],
        "neo4j",
    )
    try:
        graph.initialize()
        for index in range(3):
            current.predict(
                str(index),
                [
                    record(first + 2 * index, index + 3),
                    record(first + 2 * index + 1, index + 3),
                ],
            )
        assert outbox.synchronize_pending(database, graph) == 3
        with database.read_session() as session, session.begin():
            for row in session.scalars(select(GraphOutbox)):
                row.synchronized_at = None
        assert outbox.synchronize_pending(database, graph) == 3
        with graph.driver.session(database="neo4j") as session:
            counts = session.run(
                "MATCH (t:txn) WHERE t.transaction_id IN $ids "
                "OPTIONAL MATCH (t)-[r:has_card1]->() "
                "RETURN count(DISTINCT t) AS nodes, count(r) AS edges",
                ids=identifiers,
            ).single()
            assert counts["nodes"] == counts["edges"] == 6
            plan = (
                session.run(
                    "EXPLAIN MATCH (t:txn {transaction_id: $id}) RETURN t",
                    id=first,
                )
                .consume()
                .plan
            )
            operators = []

            def visit(node: dict) -> None:
                operators.append(node["operatorType"])
                for child in node.get("children", []):
                    visit(child)

            visit(plan)
            assert any("NodeUniqueIndexSeek" in name for name in operators)
    finally:
        with graph.driver.session(database="neo4j") as session:
            session.run(
                "MATCH (t:txn) WHERE t.transaction_id IN $ids DETACH DELETE t",
                ids=identifiers,
            ).consume()
        graph.close()


def test_pending_health_query_does_not_scan_predictions(database: Database) -> None:
    current = service(database)
    current.predict("pending", [record(3, 3)])
    statements = []

    def observe(
        connection: object,
        cursor: object,
        statement: str,
        parameters: object,
        context: object,
        executemany: bool,
    ) -> None:
        statements.append(statement)

    event.listen(database.engine, "before_cursor_execute", observe)
    try:
        assert current.pending_graph_batches() == 1
    finally:
        event.remove(database.engine, "before_cursor_execute", observe)
    assert len(statements) == 1
    assert (
        "graph_outbox" in statements[0] and "serving_predictions" not in statements[0]
    )


def test_outbox_groups_bound_dense_associations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(outbox, "MAX_PROJECTION_ASSOCIATIONS", 4)
    rows = [
        GraphOutbox(
            batch_id=i,
            attempts=0,
            payload={
                "transactions": [{"transaction_id": i}],
                "associations": {"card1": [{}, {}, {}]},
            },
        )
        for i in range(3)
    ]
    assert [len(group) for group in outbox._groups(rows)] == [1, 1, 1]


def test_worker_polls_when_commit_hint_is_lost(monkeypatch: pytest.MonkeyPatch) -> None:
    async def scenario() -> None:
        requested = Event()
        polled = Event()
        calls = []
        current = MagicMock()
        current.projection_requested = requested
        context = runtime.Runtime(
            current,
            MemoryGraph(),
            Settings(database_url="test", api_key="test", sync_interval_seconds=0.01),
        )
        stop = asyncio.Event()

        def deliver(*args: object, **kwargs: object) -> int:
            calls.append(1)
            if len(calls) == 2:
                polled.set()
            return 0

        monkeypatch.setattr(runtime, "synchronize_pending", deliver)
        task = asyncio.create_task(runtime.projection_worker(context, stop))
        try:
            assert await asyncio.to_thread(polled.wait, 2)
            assert len(calls) >= 2
        finally:
            stop.set()
            requested.set()
            await asyncio.wait_for(task, 2)

    asyncio.run(scenario())


def test_idle_wakeup_coalesces_short_bursts(monkeypatch: pytest.MonkeyPatch) -> None:
    async def scenario() -> None:
        requested, idle, delivered = Event(), Event(), Event()
        queued, sizes = [], []
        current = MagicMock()
        current.projection_requested = requested
        context = runtime.Runtime(
            current,
            MemoryGraph(),
            Settings(database_url="test", api_key="test", sync_interval_seconds=60),
        )
        stop = asyncio.Event()

        def deliver(*args: object, **kwargs: object) -> int:
            if not queued:
                idle.set()
                return 0
            sizes.append(len(queued))
            queued.clear()
            delivered.set()
            return sizes[-1]

        monkeypatch.setattr(runtime, "synchronize_pending", deliver)
        monkeypatch.setattr(runtime, "PROJECTION_COALESCE_SECONDS", 0.1)
        task = asyncio.create_task(runtime.projection_worker(context, stop))
        try:
            assert await asyncio.to_thread(idle.wait, 2)
            queued.append(1)
            requested.set()
            await asyncio.sleep(0.01)
            queued.extend([2, 3])
            assert await asyncio.to_thread(delivered.wait, 2)
            assert sizes[0] == 3
        finally:
            stop.set()
            requested.set()
            await asyncio.wait_for(task, 2)

    asyncio.run(scenario())
