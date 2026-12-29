"""Persist a synthetic batch and verify the stack with safe exact retries."""

from __future__ import annotations

import json
import os
import statistics
import time
from pathlib import Path

import httpx


def main() -> None:
    url = os.getenv("FRAUD_API_URL", "http://api:8000")
    state = Path(os.getenv("FRAUD_SMOKE_STATE", "/tmp/fraud-smoke.json"))
    with httpx.Client(
        base_url=url, headers={"X-API-Key": os.environ["FRAUD_API_KEY"]}, timeout=60
    ) as client:
        assert httpx.get(url + "/ready").status_code == 401
        if state.exists():
            saved = json.loads(state.read_text())
        else:
            contract = client.get("/dashboard/contract").json()
            row = contract["example"]
            saved = {
                "body": {
                    "transactions": [
                        row,
                        {
                            **row,
                            "TransactionID": row["TransactionID"] + 1,
                            "TransactionAmt": 1000.0,
                        },
                    ],
                    "timestamps_complete": True,
                },
                "key": "phase18-synthetic-" + str(row["TransactionID"]),
            }
            state.write_text(json.dumps(saved))
        headers = {"Idempotency-Key": saved["key"]}
        timings = []
        recorded = None
        for _ in range(6):
            start = time.perf_counter()
            response = client.post(
                "/predictions/batch", json=saved["body"], headers=headers
            )
            timings.append((time.perf_counter() - start) * 1000)
            response.raise_for_status()
            assert recorded is None or response.json() == recorded
            recorded = response.json()
        assert len(recorded["predictions"]) == 2
        if "response" in saved:
            assert saved["response"] == recorded
        saved["response"] = recorded
        total = client.get("/dashboard/overview").json()["transactions"]
        if "total" in saved:
            assert saved["total"] == total
        saved["total"] = total
        state.write_text(json.dumps(saved))
        for _ in range(30):
            ready = client.get("/ready").json()
            if ready["graph_pending_batches"] == 0:
                break
            time.sleep(1)
        assert ready["ready"] and ready["graph_pending_batches"] == 0
        selected = saved["body"]["transactions"][0]["TransactionID"]
        for mode in (
            "global",
            "transaction",
            "fraud",
            "entity",
            "community",
            "temporal",
        ):
            query = {
                "mode": mode,
                "transaction_id": selected,
                "node_limit": 50,
                "edge_limit": 100,
                "neighbors_per_entity": 3,
            }
            if mode == "entity":
                from fraud_detection.backend.graph import projection
                from fraud_detection.backend.synthetic import SOURCE_COLUMNS

                payload = projection(
                    saved["body"]["transactions"],
                    recorded["predictions"],
                    SOURCE_COLUMNS,
                )
                query.update(
                    entity_type="card1",
                    entity_key=payload["associations"]["card1"][0]["entity_key"],
                )
            response = client.post("/dashboard/graph", json=query)
            response.raise_for_status()
            assert len(response.json()["nodes"]) <= 50
        for endpoint in ("/dashboard/overview", "/dashboard/transactions", "/alerts"):
            client.get(endpoint).raise_for_status()
        mode = client.get("/model").json()["inference_mode"]
        if mode == "synthetic":
            assert any(p["review_recommended"] for p in recorded["predictions"])
            assert client.get("/alerts").json()["items"]
        print(
            json.dumps(
                {
                    "mode": mode,
                    "first_request_ms": timings[0],
                    "retry_median_ms": statistics.median(timings[1:]),
                    "graph_modes": 6,
                    "rows": 2,
                    "status": "passed",
                }
            )
        )


if __name__ == "__main__":
    main()
