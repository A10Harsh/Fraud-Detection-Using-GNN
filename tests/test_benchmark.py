"""Benchmark accounting and chronology safeguards, using synthetic metadata only."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from benchmark_metrics import aggregate, decode_stats, summary
from benchmark_workload import Workload


def test_percentiles_and_failure_categories() -> None:
    samples = [
        {
            "rows": 2,
            "status": 200,
            "error": None,
            "latency_ms": 10.0,
            "scheduled_latency_ms": 11.0,
        },
        {
            "rows": 1,
            "status": 409,
            "error": "late_tied_or_duplicate_transaction",
            "latency_ms": 2.0,
        },
        {"rows": 1, "status": 0, "error": "timeout", "latency_ms": 100.0},
        {"rows": 1, "status": 503, "error": "unavailable", "latency_ms": 20.0},
    ]
    result = aggregate("test", samples, 2.0)
    assert result["transactions_per_second"] == 1
    assert result["requests_per_second"] == 0.5
    assert result["expected_temporal_rejections"] == 1
    assert result["infrastructure_or_other_failures"] == 2
    assert result["timeouts"] == 1
    assert result["latency_ms"]["p95"] == 10
    assert summary([]) == {"count": 0}
    assert summary([1.0, 2.0, 3.0])["p50"] == 2


def test_complete_tied_groups_and_monotonic_identifiers() -> None:
    workload = Workload({"TransactionID": 1, "TransactionDT": 50})
    key, first = workload.allocate(8, "test")
    _, second = workload.allocate(1, "test")
    assert key.startswith("bench-test-")
    assert first["timestamps_complete"]
    assert len({row["TransactionDT"] for row in first["transactions"]}) == 1
    assert (
        first["transactions"][-1]["TransactionID"]
        < second["transaction"]["TransactionID"]
    )
    assert (
        first["transactions"][0]["TransactionDT"]
        < second["transaction"]["TransactionDT"]
    )
    assert "isFraud" not in second["transaction"]
    repeated = Workload({"TransactionID": 1, "TransactionDT": 50})
    assert repeated.allocate(8, "test") == (key, first)


def test_instrumentation_preserves_result_and_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = Path("docker/benchmark_server.py")
    spec = importlib.util.spec_from_file_location("benchmark_server", path)
    assert spec and spec.loader
    server = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server)

    class Calculation:
        def operation(self, value: int) -> int:
            if value < 0:
                raise ValueError("test")
            return value * 2

    server.LOCAL.active = {}
    server.timed(Calculation, "operation", "elapsed_ms")
    assert Calculation().operation(4) == 8
    with pytest.raises(ValueError):
        Calculation().operation(-1)
    assert server.LOCAL.active["elapsed_ms"] >= 0


def test_docker_cpu_stats_keep_first_row_with_ansi_prefix() -> None:
    row = decode_stats('\x1b[2J\x1b[H{"ID":"api","CPUPerc":"95.2%"}\n')
    assert row == {"ID": "api", "CPUPerc": "95.2%"}
    assert decode_stats("not JSON") is None
    assert decode_stats("null") is None


def test_comparison_rejects_incomparable_workloads() -> None:
    from compare_serving_benchmarks import comparison

    before = {"bundle_sha256": "original", "arguments": {"warmup": 10}}
    with pytest.raises(ValueError, match="bundles"):
        comparison(before, {"bundle_sha256": "different"})
    with pytest.raises(ValueError, match="warmup"):
        comparison(before, {"bundle_sha256": "original", "arguments": {"warmup": 5}})
