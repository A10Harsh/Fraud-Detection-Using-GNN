"""Operational dashboard endpoints against synthetic database fixtures."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import select

from fraud_detection.backend.app import create_app
from fraud_detection.backend.config import Settings
from fraud_detection.backend.database import Database
from fraud_detection.backend.exploration import (
    TransactionFilter,
    overview,
    search_transactions,
)
from fraud_detection.backend.performance import performance_report
from fraud_detection.backend.runtime import Runtime
from fraud_detection.backend.service import synchronize_pending
from fraud_detection.backend.tables import GraphOutbox
from test_backend import MemoryGraph, record, service

pytest_plugins = ["test_backend"]


def test_server_side_filters_pagination_and_amounts(database: Database) -> None:
    current = service(database)
    rows = [record(3, 3), record(4, 4), record(5, 5)]
    for index, row in enumerate(rows):
        row["TransactionAmt"] = (index + 1) * 10.0
    current.predict("dashboard-seed", rows)
    result = search_transactions(
        database,
        TransactionFilter(min_amount=20, sort="amount", descending=False, limit=1),
    )
    assert result["total"] == 2 and result["items"][0]["TransactionID"] == 4
    next_page = search_transactions(
        database,
        TransactionFilter(
            min_amount=20, sort="amount", descending=False, limit=1, page=1
        ),
    )
    assert next_page["items"][0]["TransactionID"] == 5
    assert next_page["has_next"] is False
    data = overview(database)
    assert data["transactions"] == 3 and data["total_amount"] == 60.0
    assert data["flagged_amount"] == 60.0
    assert sum(row["transactions"] for row in data["distribution"]) == 3
    assert sum(row["transactions"] for row in data["trends"]) == 3


def test_dashboard_api_contract_validation_and_read_only_requests(
    database: Database,
) -> None:
    current = service(database)
    settings = Settings(database_url="unused", api_key="a" * 32)
    graph = MemoryGraph()
    context = Runtime(current, graph, settings)
    context.close = graph.close
    with TestClient(create_app(settings, lambda _: context)) as client:
        headers = {"X-API-Key": "a" * 32}
        assert client.get("/dashboard/overview").status_code == 401
        contract = client.get("/dashboard/contract", headers=headers).json()
        assert "isFraud" not in contract["schema"]["properties"]
        response = client.post(
            "/dashboard/validate",
            headers=headers,
            json={"transactions": [record(3, 3)], "timestamps_complete": True},
        )
        assert response.status_code == 200 and current.analytics()["transactions"] == 0
        assert (
            client.get(
                "/dashboard/transactions?sort=drop_table", headers=headers
            ).status_code
            == 422
        )
        assert (
            client.get("/dashboard/transactions?limit=101", headers=headers).status_code
            == 422
        )
        assert (
            client.post(
                "/dashboard/graph", headers=headers, json={"mode": "transaction"}
            ).status_code
            == 422
        )


def test_missing_evaluation_evidence_returns_explicit_unavailability(
    tmp_path: Path,
) -> None:
    assert performance_report(tmp_path)["available"] is False


def test_legacy_graph_projection_uses_recorded_predictions(database: Database) -> None:
    current = service(database)
    prediction = current.predict("legacy-outbox", [record(3, 3)])["predictions"][0]
    with database.read_session() as session, session.begin():
        row = session.scalar(select(GraphOutbox))
        row.payload = {
            **row.payload,
            "transactions": [{"transaction_id": 3, "offset": 3}],
        }
    graph = MemoryGraph()
    assert synchronize_pending(database, graph) == 1
    assert graph.nodes[3]["probability"] == prediction["fraud_probability"]
    assert graph.nodes[3]["review"] == prediction["review_recommended"]
