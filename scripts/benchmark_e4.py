"""Run bounded, isolated ARM64 Docker benchmarks with the actual frozen E4 model."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import threading
import time
import uuid
from pathlib import Path

from benchmark_metrics import decode_stats, plots, summary
from benchmark_workload import workloads as workloads

ROOT = Path(__file__).resolve().parents[1]


def command(arguments: list[str], payload: str | None = None) -> str:
    """Keep subprocess failures private; never expose environment/secret contents."""
    result = subprocess.run(
        arguments, input=payload, capture_output=True, text=True, check=False
    )
    if result.returncode:
        raise RuntimeError(f"Benchmark command failed: {arguments[0:2]}")
    return result.stdout


def frozen_hashes() -> dict[str, str]:
    """Fingerprint the frozen bundle and existing checkpoints without rewriting them."""
    paths = [ROOT / "artifacts/phase14/e4_inference_bundle.zip"]
    paths.extend(sorted((ROOT / "models").rglob("*.pt")))
    result = {}
    for path in paths:
        with path.open("rb") as stream:
            result[str(path.relative_to(ROOT))] = hashlib.file_digest(
                stream, "sha256"
            ).hexdigest()
    return result


def database_metrics(compose: list[str]) -> dict:
    """Read synthetic-only SQL delivery lag and uniqueness without payload export."""
    sql = """SELECT json_build_object(
      'transactions', (SELECT count(*) FROM serving_transactions),
      'unique_transaction_ids', (SELECT count(DISTINCT transaction_id)
                                 FROM serving_transactions),
      'predictions', (SELECT count(*) FROM serving_predictions),
      'pending_batches', (SELECT count(*) FROM graph_outbox
                          WHERE synchronized_at IS NULL),
      'projection_delivery_by_phase', (SELECT json_agg(measured) FROM (
        SELECT split_part(b.idempotency_key, '-', 2) AS phase, count(*) AS batches,
          avg(extract(epoch FROM (g.synchronized_at-b.created_at))) AS mean_seconds,
          percentile_cont(0.95) WITHIN GROUP (ORDER BY
            extract(epoch FROM (g.synchronized_at-b.created_at))) AS p95_seconds,
          max(extract(epoch FROM (g.synchronized_at-b.created_at))) AS max_seconds
        FROM scoring_batches b JOIN graph_outbox g ON g.batch_id=b.id
        GROUP BY 1 ORDER BY 1) measured))"""
    return json.loads(
        command(
            [
                *compose,
                "exec",
                "-T",
                "postgres",
                "psql",
                "-U",
                "fraud",
                "-d",
                "fraud_detection",
                "-Atc",
                sql,
            ]
        )
    )


class Resources:
    """Collect Docker CPU samples and cgroup peak memory for benchmark services."""

    def __init__(self, containers: dict[str, str]) -> None:
        self.containers = containers
        self.samples: list[dict] = []
        self.process = subprocess.Popen(
            ["docker", "stats", "--format", "{{json .}}", *containers.values()],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        self.thread = threading.Thread(target=self.read, daemon=True)
        self.thread.start()

    def read(self) -> None:
        assert self.process.stdout
        for line in self.process.stdout:
            row = decode_stats(line)
            if row is not None:
                self.samples.append({"time": time.time(), **row})

    def finish(self) -> dict:
        self.process.terminate()
        self.thread.join(timeout=5)
        self.process.wait(timeout=5)
        result = {}
        for service, container in self.containers.items():
            raw = command(
                [
                    "docker",
                    "exec",
                    container,
                    "sh",
                    "-c",
                    "cat /sys/fs/cgroup/memory.peak; "
                    "cat /sys/fs/cgroup/memory.events; "
                    "cat /sys/fs/cgroup/cpu.stat",
                ]
            ).splitlines()
            counters = dict(row.split() for row in raw[1:])
            cpu = [
                float(row["CPUPerc"].removesuffix("%"))
                for row in self.samples
                if row.get("ID") == container[:12]
                or container.startswith(row.get("Container", "missing"))
            ]
            result[service] = {
                "cgroup_peak_memory_bytes": int(raw[0]),
                "cgroup_counters": counters,
                "sampled_cpu_percent": summary(cpu),
            }
        return {"services": result, "samples": self.samples}


def container_workload(args: argparse.Namespace, container: str) -> dict:
    """Run HTTP clients on the existing internal network, streaming progress."""
    probe = """import argparse, asyncio, json, sys
from pathlib import Path
sys.path.insert(0, '/benchmark')
from benchmark_workload import workloads
args = argparse.Namespace(**json.load(sys.stdin))
key = Path('/run/secrets/api_key').read_text().strip()
result = asyncio.run(workloads(args, key, 'http://api:8000'))
print('BENCHMARK_RESULT=' + json.dumps(result), flush=True)
"""
    process = subprocess.Popen(
        ["docker", "exec", "-i", container, "python", "-c", probe],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert process.stdin and process.stdout
    process.stdin.write(json.dumps(vars(args) | {"output": str(args.output)}))
    process.stdin.close()
    result = None
    for line in process.stdout:
        if line.startswith("BENCHMARK_RESULT="):
            result = json.loads(line.removeprefix("BENCHMARK_RESULT="))
        else:
            print(line.rstrip(), flush=True)
    error = process.stderr.read() if process.stderr else ""
    if process.wait() or result is None:
        (args.output / "client-failure.log").write_text(error)
        raise RuntimeError("Benchmark client failed; inspect client-failure.log")
    return result


def run(args: argparse.Namespace) -> None:
    """Own a new project and leave existing services, images and volumes untouched."""
    os.chdir(ROOT)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    project = "fraud-e4-bench-" + uuid.uuid4().hex[:10]
    initial_hashes = frozen_hashes()
    bundle = ROOT / "artifacts/phase14/e4_inference_bundle.zip"
    with bundle.open("rb") as stream:
        before = hashlib.file_digest(stream, "sha256").hexdigest()
    settings = {
        "services": {
            "api": {
                "entrypoint": ["python", "/benchmark/server.py"],
                "command": [],
                "volumes": [
                    {
                        "type": "bind",
                        "source": str(ROOT / "docker/benchmark_server.py"),
                        "target": "/benchmark/server.py",
                        "read_only": True,
                    }
                ],
            }
        }
    }
    override = output / "compose.benchmark.json"
    override.write_text(json.dumps(settings))
    compose = [
        "docker",
        "compose",
        "--project-directory",
        str(ROOT),
        "--env-file",
        str(ROOT / ".env.compose.example"),
        "-p",
        project,
        "-f",
        str(ROOT / "compose.yaml"),
        "-f",
        str(ROOT / "compose.private.yaml"),
        "-f",
        str(override),
    ]
    resources = None
    client_container = None
    client_created = False
    report = {
        "project": project,
        "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": platform.platform(),
        "arguments": vars(args) | {"output": str(output)},
        "bundle_sha256": before,
        "frozen_artifact_hashes": initial_hashes,
    }
    try:
        report["docker_capacity"] = json.loads(
            command(
                [
                    "docker",
                    "info",
                    "--format",
                    '{"architecture":"{{.Architecture}}","cpus":{{.NCPU}},"memory_bytes":{{.MemTotal}}}',
                ]
            )
        )
        # Refuse fixed API port conflicts before starting any service.
        import socket

        for port in (args.port, args.port + 1):
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", port))
        os.environ["FRAUD_API_PORT"] = str(args.port)
        os.environ["FRAUD_DASHBOARD_PORT"] = str(args.port + 1)
        started = time.perf_counter()
        command([*compose, "up", "-d", "--wait", "--wait-timeout", "300"])
        report["cold_stack_readiness_seconds"] = time.perf_counter() - started
        containers = {
            service: command([*compose, "ps", "-q", service]).strip()
            for service in ("api", "postgres", "neo4j", "dashboard")
        }
        api_image = command(
            ["docker", "inspect", "--format", "{{.Image}}", containers["api"]]
        ).strip()
        secret_file = (
            Path(
                os.getenv("FRAUD_COMPOSE_SECRETS_DIR", str(ROOT / "docker/secrets"))
            ).resolve()
            / "api_key"
        )
        client_container = project + "-client"
        command(
            [
                "docker",
                "run",
                "-d",
                "--rm",
                "--name",
                client_container,
                "--network",
                project + "_frontend",
                "--memory",
                "512m",
                "--cpus",
                "1",
                "--no-healthcheck",
                "--read-only",
                "--tmpfs",
                "/tmp:rw,noexec,nosuid,size=64m",
                "--cap-drop",
                "ALL",
                "--security-opt",
                "no-new-privileges:true",
                "--mount",
                f"type=bind,src={ROOT / 'scripts'},dst=/benchmark,readonly",
                "--mount",
                f"type=bind,src={secret_file},dst=/run/secrets/api_key,readonly",
                "--entrypoint",
                "python",
                api_image,
                "-c",
                "import time; time.sleep(7200)",
            ]
        )
        client_created = True
        containers["client"] = command(
            ["docker", "inspect", "--format", "{{.Id}}", client_container]
        ).strip()
        resources = Resources(containers)
        report.update(container_workload(args, client_container))
        raw = command([*compose, "exec", "-T", "api", "cat", "/tmp/e4-benchmark.jsonl"])
        (output / "server-timings.jsonl").write_text(raw)
        timings = [json.loads(line) for line in raw.splitlines()]
        report["startup"] = next(row for row in timings if row["kind"] == "startup")
        measured = {
            sample["key"]
            for group in report["sequential"]
            for sample in group["samples"]
            if sample["status"] == 200
        }
        report["stage_ms_by_batch"] = {}
        for size in (1, 2, 8, 32, 64, 128, 256):
            rows = [
                row
                for row in timings
                if row["kind"] == "request"
                and row.get("key") in measured
                and row["rows"] == size
            ]
            report["stage_ms_by_batch"][str(size)] = {
                name: summary([row.get(name, 0.0) for row in rows])
                for name in (
                    "features_ms",
                    "entities_ms",
                    "graph_extract_ms",
                    "forward_ms",
                    "score_ms",
                    "persist_prepare_ms",
                    "persistence_ms",
                    "service_ms",
                )
            }
        report["neo4j_sync_ms"] = summary(
            [row["duration_ms"] for row in timings if row["kind"] == "neo4j_sync"]
        )
        report["database_verification"] = database_metrics(compose)
        report["resources"] = resources.finish()
        resources = None
        image_ids = [
            command(
                ["docker", "inspect", "--format", "{{.Image}}", containers[name]]
            ).strip()
            for name in ("api", "dashboard")
        ]
        report["images"] = json.loads(
            command(["docker", "image", "inspect", *image_ids])
        )
        # Image inspection is metadata only but environment defaults may be verbose;
        # retain immutable IDs and architecture rather than complete inspect output.
        report["images"] = [
            {name: row[name] for name in ("Id", "Architecture", "Size")}
            for row in report["images"]
        ]
        report["single_target_passed"] = (
            report["sequential"][0]["latency_ms"]["p95"] < 100
            and report["sequential"][0]["successes"]
            == report["sequential"][0]["requests"]
        )
        rates = [
            row["offered_rps"]
            for row in report["sustained"]
            if row["sustainable_under_target"]
        ]
        report["maximum_observed_sustainable_rps"] = max(rates, default=None)
        report["status"] = "completed"
    except BaseException as error:
        report["status"] = "failed"
        report["failure_type"] = type(error).__name__
        raise
    finally:
        if resources:
            try:
                report["resources"] = resources.finish()
            except Exception as error:
                report["resource_collection_failure"] = type(error).__name__
        final_hashes = frozen_hashes()
        report["changed_frozen_artifacts"] = [
            name
            for name, digest in initial_hashes.items()
            if final_hashes.get(name) != digest
        ]
        with bundle.open("rb") as stream:
            report["bundle_integrity_preserved"] = (
                hashlib.file_digest(stream, "sha256").hexdigest() == before
            )
        (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
        try:
            if client_created:
                command(["docker", "stop", "--time", "5", client_container])
        finally:
            command([*compose, "down", "--timeout", "45"])
        print(
            "Benchmark containers stopped; isolated database volumes retained",
            flush=True,
        )
    from benchmark_report import verify_batch_parity, verify_parity, write_report

    report["parity"] = verify_parity(report, bundle)
    report["batch_parity"] = verify_batch_parity(report, bundle)
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    plots(report, output)
    write_report(report, output)
    if (
        not report["parity"]["passed"]
        or not report["batch_parity"]["passed"]
        or not report["bundle_integrity_preserved"]
    ):
        raise RuntimeError("Frozen inference parity or bundle integrity failed")
    print("Results:", output / "results.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/phase18/benchmark")
    )
    parser.add_argument("--port", type=int, default=28000)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repetitions", type=int, default=50)
    parser.add_argument("--concurrent-requests", type=int, default=5)
    parser.add_argument("--duration", type=float, default=30)
    parser.add_argument(
        "--rates", type=float, nargs="+", default=[0.5, 1, 1.5, 2, 3, 5]
    )
    parser.add_argument("--timeout", type=float, default=30)
    arguments = parser.parse_args()
    if (
        min(
            arguments.warmup,
            arguments.repetitions,
            arguments.concurrent_requests,
            arguments.duration,
            arguments.timeout,
            *arguments.rates,
        )
        <= 0
    ):
        parser.error("Counts, rates and durations must be positive")
    if not 1 <= arguments.port <= 65534:
        parser.error("Port must leave room for the adjacent dashboard port")
    run(arguments)
