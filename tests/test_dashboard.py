"""API-only dashboard inputs, safe graph rendering and Streamlit smoke checks."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from fraud_detection.backend.graph_explorer import GraphFilter, connected_groups
from fraud_detection.backend.schemas import TransactionInput
from fraud_detection.dashboard import common
from fraud_detection.dashboard.client import APIClient, APIError, DashboardSettings
from fraud_detection.dashboard.inputs import csv_bytes, parse_csv
from fraud_detection.dashboard.rendering import render_graph


def contract() -> dict:
    row = {name: None for name in TransactionInput.model_fields}
    row.update(
        {
            "TransactionID": 100,
            "TransactionDT": 100,
            "TransactionAmt": 12.5,
            "identity_available": False,
            "ProductCD": "W",
            "C1": 1.0,
            "card1": 1000,
        }
    )
    return {
        "schema": TransactionInput.model_json_schema(),
        "example": row,
        "body_limit": 1048576,
        "batch_limit": 256,
        "threshold": 0.22193047404289246,
        "history_offset": 99,
    }


def graph() -> dict:
    return {
        "nodes": [
            {"id": "txn:100", "type": "txn", "transaction_id": 100, "review": True},
            {"id": "device:key", "type": "device", "entity_key": "key"},
        ],
        "edges": [
            {"source": "txn:100", "target": "device:key", "relation": "has_device"}
        ],
        "entity_degree": 1,
        "mode": "transaction",
    }


def test_api_auth_idempotency_and_safe_errors() -> None:
    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/bad":
            return httpx.Response(
                409, json={"error": "private_payload_must_not_be_echoed"}
            )
        return httpx.Response(200, json={"ok": True})

    client = APIClient(
        DashboardSettings("http://backend", "a" * 32), httpx.MockTransport(respond)
    )
    try:
        client.score([contract()["example"]])
        client.score([contract()["example"]])
        assert requests[0].headers["X-API-Key"] == "a" * 32
        assert (
            requests[0].headers["Idempotency-Key"]
            == requests[1].headers["Idempotency-Key"]
        )
        with pytest.raises(APIError, match="HTTP 409") as error:
            client.get("/bad")
        assert "private_payload" not in str(error.value)
    finally:
        client.close()


def test_csv_exact_contract_and_limits() -> None:
    source = contract()
    assert parse_csv(csv_bytes([source["example"]]), source) == [source["example"]]
    for payload in (b"TransactionID,isFraud\n1,1\n", b"not,matching\n1,2\n"):
        with pytest.raises(ValueError, match="columns"):
            parse_csv(payload, source)
    with pytest.raises(ValueError, match="batch limit"):
        parse_csv(csv_bytes([source["example"]] * 257), source)
    bad = {**source["example"], "identity_available": "perhaps"}
    with pytest.raises(ValueError, match="Invalid CSV value"):
        parse_csv(csv_bytes([bad]), source)
    assert b"'=formula" in csv_bytes([{"source": "=formula"}])


def test_safe_bounded_graph_and_components() -> None:
    data = graph()
    data["nodes"][1]["entity_key"] = '</script><img src=x onerror="alert(1)">'
    document = render_graph(data)
    assert "</script><img src=x" not in document
    assert "textContent" in document and "network.on('click'" in document
    assert len(connected_groups(data["nodes"], data["edges"])) == 1
    with pytest.raises(ValueError, match="rendering limits"):
        render_graph({"nodes": data["nodes"] * 251, "edges": []})
    with pytest.raises(ValueError, match="absent endpoint"):
        render_graph({"nodes": data["nodes"][:1], "edges": data["edges"]})
    with pytest.raises(ValueError):
        GraphFilter(mode="entity", entity_key="key", entity_type="card1`) DELETE n")
    with pytest.raises(ValueError):
        GraphFilter(node_limit=501)


def _page_script(name: str) -> None:
    from fraud_detection.dashboard.graph_page import graph_page
    from fraud_detection.dashboard.overview import overview_page
    from fraud_detection.dashboard.predictions import prediction_page
    from fraud_detection.dashboard.transactions import alerts_page, transaction_page

    {
        "overview": overview_page,
        "graph": graph_page,
        "prediction": prediction_page,
        "transactions": transaction_page,
        "alerts": alerts_page,
    }[name]()


@pytest.mark.parametrize(
    "name", ["overview", "graph", "prediction", "transactions", "alerts"]
)
def test_streamlit_pages_smoke(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        payloads = {
            "/model": {"version": "E4/2"},
            "/ready": {"graph_pending_batches": 0},
            "/dashboard/overview": {
                "transactions": 0,
                "total_amount": 0,
                "flagged_transactions": 0,
                "flagged_amount": 0,
                "review_rate": 0,
                "average_probability": None,
                "trends": [],
                "distribution": [],
            },
            "/dashboard/transactions": {
                "items": [],
                "total": 0,
                "page": 0,
                "has_next": False,
            },
            "/dashboard/contract": contract(),
            "/dashboard/graph/statistics": {"nodes": 2, "relationships": 1},
            "/dashboard/graph": graph(),
            "/dashboard/performance": {
                "available": False,
                "reason": "Evidence not installed",
            },
        }
        return httpx.Response(200, json=payloads[request.url.path])

    api = APIClient(
        DashboardSettings("http://backend", "a" * 32), httpx.MockTransport(respond)
    )
    monkeypatch.setattr(common, "get_api", lambda: api)
    try:
        app = AppTest.from_function(
            _page_script, args=(name,), default_timeout=20
        ).run()
        assert not app.exception, [item.message for item in app.exception]
        assert not app.error
        if name == "graph":
            app.button[0].click().run()
            assert not app.exception
            assert "graph_result" in app.session_state
            app.button[-1].click().run()
            assert not app.exception
            assert app.session_state["graph_mode"] == "Transaction Graph"
            assert app.session_state["graph_transaction"] == "100"
    finally:
        api.close()


def test_dashboard_entrypoint_configuration_failure_is_safe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("FRAUD_API_KEY", raising=False)
    common.get_api.clear()
    app = AppTest.from_file(
        str(Path("src/fraud_detection/dashboard/app.py").resolve()), default_timeout=20
    ).run()
    assert not app.exception
    assert app.error


def test_dashboard_has_no_model_or_database_imports() -> None:
    for path in Path("src/fraud_detection/dashboard").glob("*.py"):
        text = path.read_text()
        assert "fraud_detection.models" not in text
        assert (
            "sqlalchemy" not in text
            and "neo4j" not in text
            and "E4InferenceEngine" not in text
        )
