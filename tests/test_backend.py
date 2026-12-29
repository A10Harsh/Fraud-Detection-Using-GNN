"""Synthetic API, atomicity, temporal isolation and restart recovery checks."""

from __future__ import annotations

import os
import threading
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, func, select, text
from sqlalchemy.orm import Session
from sqlalchemy.schema import CreateSchema, DropSchema

from fraud_detection.backend.app import create_app
from fraud_detection.backend.config import Settings, validate_availability
from fraud_detection.backend.database import Database
from fraud_detection.backend.graph import Neo4jGraph, projection
from fraud_detection.backend.runtime import Runtime
from fraud_detection.backend.schemas import BatchRequest, TransactionInput
from fraud_detection.backend.service import (
    InferenceService,
    ServiceError,
    synchronize_pending,
)
from fraud_detection.backend.tables import (
    Base,
    GraphOutbox,
    Prediction,
    ScoringBatch,
    Transaction,
)
from fraud_detection.models.phase9a_standalone import ENTITIES, FEATURES
from test_phase14_inference import engine as synthetic_engine

SOURCE_COLUMNS = {
    **{kind: kind for kind in ENTITIES},
    "p_email": "P_emaildomain",
    "r_email": "R_emaildomain",
    "device": "DeviceInfo",
    "devtype": "DeviceType",
    "os": "id_30",
    "browser": "id_31",
}


class MemoryGraph:
    """In-memory projection boundary for deterministic outage/retry tests."""

    def __init__(self) -> None:
        self.fail = False
        self.nodes: dict[int, dict] = {}
        self.deliveries = 0

    def synchronize(self, payload: dict) -> None:
        if self.fail:
            raise ConnectionError("simulated graph outage")
        self.deliveries += 1
        for row in payload["transactions"]:
            self.nodes[row["transaction_id"]] = row

    def neighborhood(self, transaction_id: int, limit: int) -> dict:
        return {"transaction_id": transaction_id, "neighbors": [], "limit": limit}

    def health(self) -> bool:
        return not self.fail

    def close(self) -> None:
        pass


def record(identifier: int, offset: int, card: int | None = 1000) -> dict:
    row = {column: None for column in SOURCE_COLUMNS.values()}
    row.update(
        {
            "TransactionID": identifier,
            "TransactionDT": offset,
            "TransactionAmt": 1.0,
            "identity_available": False,
            "C1": None,
            "D1": None,
            "V13": None,
            "ProductCD": "W",
            "DeviceType": None,
            "card1": card,
        }
    )
    return row


def model() -> object:
    instance = synthetic_engine()
    instance.data = replace(
        instance.data,
        manifest={
            **instance.data.manifest,
            "entities": SOURCE_COLUMNS,
            "features": list(FEATURES),
        },
    )
    return instance


@pytest.fixture
def database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Database]:
    """Use isolated PostgreSQL schemas or a data-free SQLite unit fixture."""
    url = os.getenv("FRAUD_TEST_DATABASE_URL")
    if url:
        admin = create_engine(url)
        schema = "test_phase15_" + uuid.uuid4().hex
        with admin.begin() as connection:
            connection.execute(CreateSchema(schema))
        separator = "&" if "?" in url else "?"
        scoped = url + separator + f"options=-csearch_path%3D{schema}"
        monkeypatch.setenv("FRAUD_DATABASE_URL", scoped)
        db = Database(scoped)
        try:
            command.upgrade(Config("alembic_backend.ini"), "head")
            db.acquire_writer()
            yield db
        finally:
            db.close()
            with admin.begin() as connection:
                connection.execute(DropSchema(schema, cascade=True))
            admin.dispose()
    else:
        db = Database(f"sqlite:///{tmp_path / 'synthetic.db'}")
        Base.metadata.create_all(db.engine)
        # Only this unit fixture bypasses the production PostgreSQL lease requirement.
        db.writer = db.engine.connect()
        yield db
        db.writer.close()
        db.writer = None
        db.close()


def service(database: Database) -> InferenceService:
    instance = model()
    availability = validate_availability(
        Path("configs/api/feature_availability.yaml"), SOURCE_COLUMNS
    )
    result = InferenceService(instance, database, "a" * 64, availability)
    result.recover()
    return result


def test_idempotency_and_restart_parity(database: Database) -> None:
    current = service(database)
    records = [record(3, 3), record(4, 3), record(5, 4)]
    response = current.predict("first", records)
    assert [row["raw_score"] for row in response["predictions"]] == [2.0, 2.0, 4.0]
    assert current.predict("first", records) == response
    with pytest.raises(ServiceError, match="payload_conflict"):
        current.predict("first", [record(6, 5)])
    recovered = service(database)
    assert len(recovered.engine.features) == len(current.engine.features)
    assert recovered.predict("second", [record(6, 5)]) == current.predict(
        "second", [record(6, 5)]
    )
    assert current.analytics()["transactions"] == 4


def test_late_and_tied_requests_rejected_without_changes(database: Database) -> None:
    current = service(database)
    current.predict("first", [record(3, 3), record(4, 3)])
    for row in (record(5, 2), record(5, 3), record(3, 4)):
        with pytest.raises(ServiceError, match="late_tied_or_duplicate"):
            current.predict(uuid.uuid4().hex, [row])
    assert current.analytics()["transactions"] == 2


def test_concurrent_duplicate_requests_commit_once(database: Database) -> None:
    current = service(database)
    barrier = threading.Barrier(2)

    def send() -> dict:
        barrier.wait(timeout=5)
        return current.predict("concurrent", [record(3, 3)])

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: send(), range(2)))
    assert results[0] == results[1]
    assert current.analytics()["transactions"] == 1
    assert len(current.engine.history_times) == 3


def test_concurrent_same_time_distinct_requests_cannot_exchange_context(
    database: Database,
) -> None:
    current = service(database)

    def send(identifier: int) -> int:
        try:
            current.predict(str(identifier), [record(identifier, 3)])
            return 200
        except ServiceError as exc:
            return exc.status

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(send, [3, 4])) == [200, 409]
    assert current.engine.features[-1][8] == 2.0


def test_database_failure_rolls_back_history_and_restart_required(
    database: Database,
) -> None:
    current = service(database)

    def fail(
        connection: object,
        cursor: object,
        statement: str,
        parameters: object,
        context: object,
        executemany: bool,
    ) -> None:
        # Fail the actual SQL write, including the bulk-insert path.
        if statement.startswith("INSERT INTO serving_predictions"):
            raise RuntimeError("synthetic persistence failure")

    event.listen(database.writer, "before_cursor_execute", fail)
    try:
        with pytest.raises(ServiceError, match="restart_required"):
            current.predict("failed", [record(3, 3), record(4, 4)])
    finally:
        event.remove(database.writer, "before_cursor_execute", fail)
    assert len(current.engine.features) == 2
    assert not current.ready
    assert not current.projection_requested.is_set()
    with database.read_session() as session:
        for table in (ScoringBatch, Transaction, Prediction, GraphOutbox):
            assert session.scalar(select(func.count()).select_from(table)) == 0
    recovered = service(database)
    assert (
        recovered.predict("recovered", [record(3, 3)])["predictions"][0]["raw_score"]
        == 2.0
    )


def test_partial_input_failure_restores_earlier_timestamp_groups(
    database: Database,
) -> None:
    current = service(database)
    bad = record(4, 4)
    bad["TransactionAmt"] = -1
    with pytest.raises(ServiceError, match="invalid_frozen_feature"):
        current.predict("failed", [record(3, 3), bad])
    assert current.ready and len(current.engine.features) == 2
    assert current.predict("ok", [record(3, 3)])["predictions"][0]["raw_score"] == 2.0


def test_lost_commit_acknowledgment_recovers_authoritative_result(
    database: Database,
) -> None:
    current = service(database)

    def lose_ack(session: Session) -> None:
        raise RuntimeError("synthetic lost commit acknowledgment")

    event.listen(Session, "after_commit", lose_ack)
    try:
        with pytest.raises(ServiceError, match="restart_required"):
            current.predict("ambiguous", [record(3, 3)])
    finally:
        event.remove(Session, "after_commit", lose_ack)
    assert not current.ready and len(current.engine.features) == 2
    recovered = service(database)
    assert len(recovered.engine.features) == 3
    assert (
        recovered.predict("ambiguous", [record(3, 3)])["predictions"][0]["raw_score"]
        == 2.0
    )


def test_restart_rejects_corrupted_prediction_evidence(database: Database) -> None:
    current = service(database)
    current.predict("first", [record(3, 3)])
    with database.read_session() as session, session.begin():
        row = session.scalar(select(ScoringBatch))
        row.response = {
            **row.response,
            "predictions": [{**row.response["predictions"][0], "raw_score": -100.0}],
        }
    with pytest.raises(RuntimeError, match="prediction parity failed"):
        service(database)


def test_outbox_outage_retry_and_missing_entities(database: Database) -> None:
    current = service(database)
    current.predict("first", [record(3, 3, None), record(4, 3, 9999)])
    graph = MemoryGraph()
    graph.fail = True
    assert synchronize_pending(database, graph) == 0
    assert current.analytics()["graph_pending_batches"] == 1
    graph.fail = False
    assert synchronize_pending(database, graph) == 1
    assert synchronize_pending(database, graph) == 0
    assert len(graph.nodes) == 2
    with database.read_session() as session:
        row = session.scalar(select(GraphOutbox))
        assert row.attempts == 2 and row.synchronized_at is not None
        assert len(row.payload["associations"]["card1"]) == 1


def test_api_auth_contracts_and_pagination(database: Database) -> None:
    current = service(database)
    graph = MemoryGraph()
    settings = Settings(
        database_url="unused", api_key="a" * 32, sync_interval_seconds=0.1
    )
    context = Runtime(current, graph, settings)
    # Fixture owns database lifetime, so only close the graph at test lifespan exit.
    context.close = graph.close
    with TestClient(create_app(settings, lambda _: context)) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/model").status_code == 401
        headers = {"X-API-Key": "a" * 32, "Idempotency-Key": "api-one"}
        body = {"transaction": record(3, 3), "timestamps_complete": True}
        response = client.post("/predictions", json=body, headers=headers)
        assert response.status_code == 200, response.text
        assert response.json()["status"] == "experimental_portfolio_only"
        assert (
            client.post("/predictions", json=body, headers=headers).json()
            == response.json()
        )
        assert (
            client.get("/transactions?limit=1", headers=headers).json()["next_after"]
            == 3
        )
        assert client.get("/analytics", headers=headers).json()["transactions"] == 1
        assert client.get("/ready", headers=headers).status_code == 200
        assert client.get("/alerts", headers=headers).status_code == 200
        assert client.get("/graph/neighborhood/3", headers=headers).status_code == 200
        assert (
            client.get("/model", headers=headers).json()["production_approved"] is False
        )
        body["transaction"]["isFraud"] = 1
        rejected = client.post("/predictions", json=body, headers=headers)
        assert rejected.status_code == 422 and "input" not in rejected.text
        oversized = b"x" * (settings.max_body_bytes + 1)
        assert (
            client.post("/predictions", content=oversized, headers=headers).status_code
            == 413
        )


def test_schema_bounds_and_availability(tmp_path: Path) -> None:
    from pydantic import ValidationError

    TransactionInput.model_validate(record(3, 3))
    for changed in ({"isFraud": 1}, {"TransactionDT": 3.5}, {"V13": float("nan")}):
        with pytest.raises(ValidationError):
            TransactionInput.model_validate({**record(3, 3), **changed})
    with pytest.raises(ValidationError):
        BatchRequest.model_validate(
            {"transactions": [record(3, 4), record(4, 3)], "timestamps_complete": True}
        )
    with pytest.raises(ValidationError):
        BatchRequest.model_validate(
            {"transactions": [record(3, 3)], "timestamps_complete": False}
        )
    invalid = tmp_path / "availability.yaml"
    invalid.write_text("version: 1\nstatus: production\n")
    with pytest.raises(ValueError, match="declaration"):
        validate_availability(invalid, SOURCE_COLUMNS)


def test_projection_typed_namespace_and_no_missing_shared_node() -> None:
    rows = [record(3, 3), record(4, 3, None)]
    rows[0]["card2"] = 1000
    states = {kind: "known" for kind in ENTITIES}
    payload = projection(rows, [{"entity_status": states}] * 2, SOURCE_COLUMNS)
    assert len(payload["associations"]) == 14
    assert len(payload["associations"]["card1"]) == 1
    assert (
        payload["associations"]["card1"][0]["entity_key"]
        != payload["associations"]["card2"][0]["entity_key"]
    )


@pytest.mark.skipif(
    not os.getenv("FRAUD_TEST_DATABASE_URL"),
    reason="requires dedicated PostgreSQL test database",
)
def test_postgres_single_writer_lease_and_migration(database: Database) -> None:
    with database.read_session() as session:
        assert (
            session.execute(
                text("SELECT version_num FROM alembic_version")
            ).scalar_one()
            == "0015_backend"
        )
    other = Database(str(database.engine.url.render_as_string(hide_password=False)))
    try:
        with pytest.raises(RuntimeError, match="already owns"):
            other.acquire_writer()
    finally:
        other.close()


@pytest.mark.skipif(
    not os.getenv("FRAUD_TEST_NEO4J_URI") or not os.getenv("FRAUD_TEST_DATABASE_URL"),
    reason="requires dedicated PostgreSQL and Neo4j test services",
)
def test_committed_outbox_projects_idempotently_to_live_neo4j(
    database: Database,
) -> None:
    current = service(database)
    first_id = 9_000_000_000 + int(uuid.uuid4().hex[:8], 16)
    records = [
        record(first_id, 3),
        record(first_id + 1, 4),
        record(first_id + 2, 4),
        record(first_id + 3, 5),
    ]
    graph = Neo4jGraph(
        os.environ["FRAUD_TEST_NEO4J_URI"],
        "neo4j",
        os.environ["FRAUD_NEO4J_PASSWORD"],
        "neo4j",
    )
    try:
        graph.initialize()
        current.predict("live-projection", records)
        assert synchronize_pending(database, graph) == 1
        # Simulate losing the PostgreSQL acknowledgment after Neo4j commits.
        with database.read_session() as session, session.begin():
            session.scalar(select(GraphOutbox)).synchronized_at = None
        assert synchronize_pending(database, graph) == 1
        result = graph.neighborhood(first_id + 1, 5)
        history = result["neighbors"][0]["history"]
        assert history == [{"transaction_id": first_id, "offset": 3}]
    finally:
        with graph.driver.session(database="neo4j") as session:
            session.run(
                "MATCH (t:txn) WHERE t.transaction_id IN $ids DETACH DELETE t",
                ids=[row["TransactionID"] for row in records],
            ).consume()
        graph.close()
