"""Synthetic seed requests and bounded local API benchmark; no dataset access."""

from __future__ import annotations

import argparse
import json
import os
import resource
import socket
import statistics
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Thread

import httpx
import uvicorn
from sqlalchemy import update

from fraud_detection.backend.app import create_app
from fraud_detection.backend.config import Settings
from fraud_detection.backend.database import Database
from fraud_detection.backend.schemas import TransactionInput
from fraud_detection.backend.tables import GraphOutbox


def synthetic_records(start_id: int, offset: int, count: int) -> list[dict]:
    """One complete tied group with a known shared attribute and explicit nulls."""
    rows = []
    for index in range(count):
        row = {name: None for name in TransactionInput.model_fields}
        row.update(
            {
                "TransactionID": start_id + index,
                "TransactionDT": offset,
                "TransactionAmt": 12.5,
                "identity_available": False,
                "ProductCD": "W",
                "C1": 1.0,
                "card1": 1000,
            }
        )
        rows.append(row)
    return rows


def seed(url: str, key: str, start_id: int, count: int) -> dict:
    """Submit synthetic rows to an already-running authenticated local API."""
    with httpx.Client(base_url=url, headers={"X-API-Key": key}, timeout=30) as client:
        information = client.get("/model")
        information.raise_for_status()
        offset = information.json()["history_offset"] + 1
        response = client.post(
            "/predictions/batch",
            headers={"Idempotency-Key": f"synthetic-seed-{start_id}"},
            json={
                "transactions": synthetic_records(start_id, offset, count),
                "timestamps_complete": True,
            },
        )
        response.raise_for_status()
        return response.json()


@contextmanager
def _local_server(settings: Settings) -> Iterator[str]:
    """Run the real lifespan and HTTP stack on a temporary loopback port."""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        server = uvicorn.Server(
            uvicorn.Config(create_app(settings), access_log=False, log_level="error")
        )
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        deadline = time.monotonic() + 60
        try:
            while not server.started:
                if not thread.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError("Benchmark API startup failed or timed out")
                time.sleep(0.01)
            yield f"http://127.0.0.1:{listener.getsockname()[1]}"
        finally:
            server.should_exit = True
            thread.join(timeout=30)
            if thread.is_alive():
                raise RuntimeError("Benchmark API did not stop within 30 seconds")


def benchmark(
    settings: Settings,
    output: Path,
    requests: int = 20,
    batch_size: int = 8,
    start_id: int = 9_100_000_000,
) -> dict:
    """Measure loopback HTTP/validation/E4/SQL commits, excluding graph delivery.

    This writes synthetic observations into the configured database. Use a dedicated
    benchmark database. Neo4j delivery remains asynchronous and is measured separately.
    """
    if not 1 <= batch_size <= settings.max_batch_size or not 1 <= requests <= 100:
        raise ValueError("Benchmark request count or batch size out of bounds")
    started = time.perf_counter()
    with (
        _local_server(settings) as url,
        httpx.Client(base_url=url, timeout=30) as client,
    ):
        startup = time.perf_counter() - started
        headers = {"X-API-Key": settings.api_key}
        information = client.get("/model", headers=headers)
        information.raise_for_status()
        offset = information.json()["history_offset"] + 1
        latencies = []
        for iteration in range(requests + 1):
            rows = synthetic_records(
                start_id + iteration * batch_size, offset + iteration, batch_size
            )
            begin = time.perf_counter()
            response = client.post(
                "/predictions/batch",
                headers={
                    **headers,
                    "Idempotency-Key": f"benchmark-{start_id}-{iteration}",
                },
                json={"transactions": rows, "timestamps_complete": True},
            )
            response.raise_for_status()
            if iteration:  # One warm-up request is persisted but not timed.
                latencies.append((time.perf_counter() - begin) * 1000)
        result = {
            "status": "synthetic_local_only",
            "requests": requests,
            "batch_size": batch_size,
            "startup_seconds": startup,
            "mean_latency_ms": statistics.mean(latencies),
            "median_latency_ms": statistics.median(latencies),
            "p95_latency_ms": sorted(latencies)[int(0.95 * (requests - 1))],
            "transactions_per_second": batch_size * 1000 / statistics.mean(latencies),
            "peak_process_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / 1024**2,
            "transport": "loopback_http_uvicorn",
            "neo4j": "asynchronous_outbox_excluded_from_response_latency",
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic Phase 15 demonstrations")
    parser.add_argument("action", choices=("seed", "benchmark", "requeue-graph"))
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--start-id", type=int, default=9_100_000_000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/phase15/benchmark.json")
    )
    args = parser.parse_args()
    if args.action == "seed":
        if not 1 <= args.batch_size <= 256:
            parser.error("batch size must be between 1 and 256")
        result = seed(
            args.url, os.environ["FRAUD_API_KEY"], args.start_id, args.batch_size
        )
    elif args.action == "benchmark":
        result = benchmark(
            Settings.from_env(),
            args.output,
            args.requests,
            args.batch_size,
            args.start_id,
        )
    else:
        database = Database(os.environ["FRAUD_DATABASE_URL"])
        try:
            with database.read_session() as session, session.begin():
                updated = session.execute(
                    update(GraphOutbox).values(synchronized_at=None)
                )
                result = {"requeued_graph_batches": updated.rowcount}
        finally:
            database.close()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
