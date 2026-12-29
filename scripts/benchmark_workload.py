"""Ordered synthetic E4 workloads over real authenticated HTTP endpoints."""

from __future__ import annotations

import argparse
import asyncio
import time

import httpx
from benchmark_metrics import aggregate, summary


class Workload:
    """Allocate reproducible complete tied groups; never read historical rows."""

    def __init__(self, example: dict) -> None:
        self.example = example
        self.identifier = max(9_000_000_000, example["TransactionID"])
        self.offset = example["TransactionDT"]
        self.sequence = 0
        self.responses: list[dict] = []

    def allocate(self, size: int, phase: str) -> tuple[str, dict]:
        self.sequence += 1
        self.offset += 1
        rows = []
        for index in range(size):
            rows.append(
                {
                    **self.example,
                    "TransactionID": self.identifier,
                    "TransactionDT": self.offset,
                    "TransactionAmt": float(
                        1 + (self.sequence * 17 + index * 13) % 500
                    ),
                    "C1": float(index % 5),
                    # A known card creates real temporal neighbors from frozen history.
                    "card1": 1000,
                }
            )
            self.identifier += 1
        return f"bench-{phase}-{self.sequence}", {
            "transaction" if size == 1 else "transactions": rows[0]
            if size == 1
            else rows,
            "timestamps_complete": True,
        }

    async def request(
        self, client: httpx.AsyncClient, size: int, phase: str, due: float | None = None
    ) -> dict:
        key, body = self.allocate(size, phase)
        started = time.perf_counter()
        endpoint = "/predictions" if size == 1 else "/predictions/batch"
        try:
            response = await client.post(
                endpoint, json=body, headers={"Idempotency-Key": key}
            )
            status = response.status_code
            result = response.json()
            error = result.get("error")
            if status == 200 and len(self.responses) < 32:
                rows = [body["transaction"]] if size == 1 else body["transactions"]
                self.responses.append(
                    {"records": rows, "predictions": result["predictions"]}
                )
        except httpx.TimeoutException:
            status, error = 0, "timeout"
        except httpx.HTTPError:
            status, error = -1, "transport_failure"
        ended = time.perf_counter()
        return {
            "key": key,
            "rows": size,
            "status": status,
            "error": error,
            "latency_ms": (ended - started) * 1000,
            "scheduled_latency_ms": (ended - (due or started)) * 1000,
        }


async def drain(client: httpx.AsyncClient, timeout: float = 180) -> dict:
    started = time.perf_counter()
    peak = 0
    while time.perf_counter() - started < timeout:
        response = await client.get("/ready")
        response.raise_for_status()
        pending = response.json()["graph_pending_batches"]
        peak = max(peak, pending)
        if pending == 0:
            return {
                "drain_seconds": time.perf_counter() - started,
                "initial_pending": peak,
            }
        await asyncio.sleep(0.2)
    return {
        "drain_seconds": time.perf_counter() - started,
        "timed_out": True,
        "pending": pending,
    }


async def workloads(args: argparse.Namespace, key: str, url: str) -> dict:
    limits = httpx.Limits(max_connections=60, max_keepalive_connections=60)
    async with httpx.AsyncClient(
        base_url=url, headers={"X-API-Key": key}, timeout=args.timeout, limits=limits
    ) as client:
        contract = (await client.get("/dashboard/contract")).json()
        model = (await client.get("/model")).json()
        assert model["inference_mode"] == "e4"
        workload = Workload(contract["example"])
        for _ in range(args.warmup):
            result = await workload.request(client, 1, "warmup")
            assert result["status"] == 200
        report = {"model": model, "sequential": [], "concurrent": [], "sustained": []}
        for size in (1, 2, 8, 32, 64, 128, 256):
            samples = []
            started = time.perf_counter()
            for _ in range(args.repetitions):
                samples.append(await workload.request(client, size, f"batch{size}"))
            result = aggregate(
                f"batch-{size}", samples, time.perf_counter() - started, batch_size=size
            )
            result["graph_drain"] = await drain(client)
            report["sequential"].append(result)
            print(
                f"Batch {size}: P95={result['latency_ms'].get('p95', 0):.2f}ms",
                flush=True,
            )
        # Closed-loop independent clients submit new groups concurrently. Timestamp
        # allocation is ordered; transport/worker scheduling can reorder arrival.
        for clients in (1, 5, 10, 20, 50):
            started = time.perf_counter()

            async def worker(concurrency: int = clients) -> list[dict]:
                return [
                    await workload.request(client, 1, f"concurrent{concurrency}")
                    for _ in range(args.concurrent_requests)
                ]

            groups = await asyncio.gather(*(worker() for _ in range(clients)))
            samples = [row for group in groups for row in group]
            result = aggregate(
                f"clients-{clients}",
                samples,
                time.perf_counter() - started,
                clients=clients,
            )
            result["graph_drain"] = await drain(client)
            report["concurrent"].append(result)
            print(
                f"Clients {clients}: "
                f"{result['successes']}/{result['requests']} accepted",
                flush=True,
            )
        for rate in args.rates:
            samples = []
            started = time.perf_counter()
            count = max(1, int(rate * args.duration))
            for index in range(count):
                due = started + index / rate
                await asyncio.sleep(max(0, due - time.perf_counter()))
                samples.append(await workload.request(client, 1, f"rate{rate}", due))
            # Include the final idle slot so achieved throughput uses the complete
            # offered window instead of ending one inter-arrival period early.
            await asyncio.sleep(max(0, started + args.duration - time.perf_counter()))
            elapsed = time.perf_counter() - started
            result = aggregate(
                f"sustained-{rate}",
                samples,
                elapsed,
                offered_rps=rate,
                scheduled_duration_seconds=args.duration,
            )
            result["graph_drain"] = await drain(client)
            result["sustainable_under_target"] = (
                result["successes"] == count
                and result["scheduled_latency_ms"].get("p95", float("inf")) < 100
                and elapsed <= args.duration * 1.05
                and result["graph_drain"]["drain_seconds"] <= 5
                and not result["graph_drain"].get("timed_out")
            )
            report["sustained"].append(result)
            print(
                f"Rate {rate}: scheduled P95="
                f"{result['scheduled_latency_ms'].get('p95', 0):.2f}ms, "
                f"elapsed={elapsed:.1f}s",
                flush=True,
            )
            if elapsed > args.duration * 2 or result["graph_drain"].get("timed_out"):
                print(
                    "Stopped increasing load: ingestion or projection backlog",
                    flush=True,
                )
                break
        # Measure investigation Neo4j extraction separately from model graph sampling.
        graph = []
        selected = workload.responses[0]["records"][0]["TransactionID"]
        for _ in range(args.repetitions):
            started = time.perf_counter()
            response = await client.get(f"/graph/neighborhood/{selected}")
            response.raise_for_status()
            graph.append((time.perf_counter() - started) * 1000)
        report["neo4j_neighborhood_http_ms"] = summary(graph)
        report["parity_inputs"] = workload.responses
        report["final_model"] = (await client.get("/model")).json()
        report["final_analytics"] = (await client.get("/analytics")).json()
        report["final_graph_statistics"] = (
            await client.get("/dashboard/graph/statistics")
        ).json()
        return report
