"""Verify scoring parity and write a bounded local E4 performance report."""

from __future__ import annotations

import json
from pathlib import Path


def verify_parity(report: dict, bundle: Path) -> dict:
    """Replay the first ordered HTTP groups natively without changing artifacts."""
    from fraud_detection.models.phase14_inference import E4InferenceEngine

    engine = E4InferenceEngine(bundle, model_version=report["model"]["version"])
    raw_difference = 0.0
    probability_difference = 0.0
    flags = True
    count = 0
    for group in report["parity_inputs"]:
        actual = engine.score_batch(group["records"])
        for native, container in zip(actual, group["predictions"], strict=True):
            raw_difference = max(
                raw_difference, abs(native["raw_score"] - container["raw_score"])
            )
            probability_difference = max(
                probability_difference,
                abs(native["fraud_probability"] - container["fraud_probability"]),
            )
            flags &= native["review_recommended"] == container["review_recommended"]
            count += 1
    return {
        "rows": count,
        "max_raw_difference": raw_difference,
        "max_probability_difference": probability_difference,
        "review_flags_match": flags,
        "tolerance": 1e-6,
        "passed": count > 0
        and raw_difference <= 1e-6
        and probability_difference <= 1e-6
        and flags,
    }


def verify_batch_parity(report: dict, bundle: Path) -> dict:
    """Check every requested batch size against the same unmodified image/kernel."""
    import subprocess

    from benchmark_workload import Workload

    from fraud_detection.models.phase14_inference import E4InferenceEngine

    workload = Workload(report["parity_inputs"][0]["records"][0])
    groups = []
    for size in (1, 2, 8, 32, 64, 128, 256):
        _, body = workload.allocate(size, "parity")
        groups.append([body["transaction"]] if size == 1 else body["transactions"])
    engine = E4InferenceEngine(bundle, model_version=report["model"]["version"])
    native = [engine.score_batch(group) for group in groups]
    probe = """import json, sys
from pathlib import Path
from fraud_detection.models.phase14_inference import E4InferenceEngine
payload = json.load(sys.stdin)
engine = E4InferenceEngine(Path('/bundle.zip'), model_version=payload['version'])
print(json.dumps([engine.score_batch(group) for group in payload['groups']]))
"""
    result = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "-i",
            "--network",
            "none",
            "--memory",
            "2g",
            "--cpus",
            "2",
            "--no-healthcheck",
            "--mount",
            f"type=bind,src={bundle.resolve()},dst=/bundle.zip,readonly",
            "--entrypoint",
            "python",
            report["images"][0]["Id"],
            "-c",
            probe,
        ],
        input=json.dumps({"groups": groups, "version": report["model"]["version"]}),
        text=True,
        capture_output=True,
        check=True,
        timeout=60,
    )
    container = json.loads(result.stdout)
    outcomes = []
    for left, right in zip(native, container, strict=True):
        raw = max(
            abs(a["raw_score"] - b["raw_score"])
            for a, b in zip(left, right, strict=True)
        )
        probability = max(
            abs(a["fraud_probability"] - b["fraud_probability"])
            for a, b in zip(left, right, strict=True)
        )
        flags = all(
            a["review_recommended"] == b["review_recommended"]
            for a, b in zip(left, right, strict=True)
        )
        outcomes.append(
            {
                "batch_size": len(left),
                "max_raw_difference": raw,
                "max_probability_difference": probability,
                "review_flags_match": flags,
                "passed": raw <= 1e-6 and probability <= 1e-6 and flags,
            }
        )
    return {"batches": outcomes, "passed": all(row["passed"] for row in outcomes)}


def write_report(report: dict, destination: Path) -> None:
    """Create a concise Markdown account from measured observations only."""
    lines = [
        "# Phase 18 — Local frozen E4 performance",
        "",
        f"Observed {report['started_at_utc']} on {report['host']}. "
        "Linux ARM64 Docker, one API worker, CPU-only E4. "
        "A separate client container has a 1-CPU/512-MiB limit and uses the "
        "existing internal frontend network. "
        "These measurements do not establish production capacity.",
        "",
        "## Method and acceptance criteria",
        "",
        "Fresh uniquely named Compose project and PostgreSQL/Neo4j volumes; "
        "no pre-existing database is attached. Frozen bundle is mounted read-only. "
        "Images are already present: cold start excludes build/pull and does not "
        "flush the host page cache. Full readiness includes "
        "migrations and dashboard health.",
        "",
        f"{report['arguments']['warmup']} ordered warm-up requests; "
        f"{report['arguments']['repetitions']} new requests per batch size; "
        "each batch is one complete tied-timestamp group, "
        "later than all prior history. "
        "Deterministic invented amounts and card1=1000 "
        "exercise frozen/dynamic history. "
        "No restricted rows are printed or exported. All successes are new scoring, "
        "not idempotency-cache hits. HTTP includes validation, "
        "writer queue, preprocessing, "
        "sampling, model, calibration, SQL commit and response transfer.",
        "",
        "Provisional single-transaction target: P95 HTTP latency <100 ms with one "
        "client and warm model. A tested offered rate is called sustainable only when "
        "all new requests succeed, scheduled-arrival P95 <100 ms, elapsed work fits "
        "within 105% of the offered duration and the Neo4j outbox drains within 5 s. "
        "Scheduled latency includes producer backlog to avoid hiding overload. "
        "This is a bounded test criterion, not a long-term stability proof.",
        "",
        "Concurrent clients allocate increasing offsets but "
        "transport/worker scheduling "
        "can reorder arrivals. Temporal 409 rejections remain separate from failures "
        "and are excluded from successful throughput. Server history updates and "
        "PostgreSQL writer safeguards remain serialized.",
        "",
        "## Startup",
        "",
        f"- Cold Compose readiness: {report['cold_stack_readiness_seconds']:.2f} s.",
        f"- E4 initialization/load: {report['startup']['model_load_ms']:.2f} ms.",
        f"- Runtime construction: {report['startup']['runtime_build_ms']:.2f} ms.",
        "- API process entry to constructed runtime: "
        f"{report['startup']['process_to_runtime_ready_ms']:.2f} ms.",
        "",
        "## Sequential inference",
        "",
        "| Batch | N | Mean ms | P50 | P90 | P95 | P99 | Min | Max | Req/s | Tx/s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["sequential"]:
        stats = row["latency_ms"]
        values = " | ".join(
            f"{stats[name]:.2f}"
            for name in ("mean", "p50", "p90", "p95", "p99", "min", "max")
        )
        lines.append(
            f"| {row['batch_size']} | {stats['count']} | {values} | "
            f"{row['requests_per_second']:.2f} | "
            f"{row['transactions_per_second']:.2f} |"
        )
    verdict = "PASS" if report["single_target_passed"] else "FAIL"
    lines += [
        "",
        f"Single-transaction target: **{verdict}**. "
        "Throughput above covers the active HTTP phase; asynchronous graph drain "
        "is reported separately and excluded from that denominator.",
        "",
        "## Component timing",
        "",
        "Timing wrappers are mounted only for this benchmark; production source, "
        "thresholds and algorithms are unchanged. Timers use wall time and add some "
        "overhead. Feature/entity and graph sampling timers accumulate per group; "
        "forward time encloses the model forward call only. Persistence covers "
        "ORM staging, investigation payload construction and PostgreSQL commit "
        "after scoring, so it is not pure database wire time. Nested timings must "
        "not be added to inclusive score/service timings.",
        "",
        "| Batch | Features mean ms | Entity lookup | "
        "In-memory graph extraction | Forward | Persistence |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for size, stages in report["stage_ms_by_batch"].items():
        values = " | ".join(
            f"{stages[name]['mean']:.3f}"
            for name in (
                "features_ms",
                "entities_ms",
                "graph_extract_ms",
                "forward_ms",
                "persistence_ms",
            )
        )
        lines.append(f"| {size} | {values} |")
    lines += [
        "",
        f"Investigation Neo4j neighborhood HTTP mean/P95: "
        f"{report['neo4j_neighborhood_http_ms']['mean']:.2f}/"
        f"{report['neo4j_neighborhood_http_ms']['p95']:.2f} ms. "
        f"Asynchronous Neo4j projection mean/P95: "
        f"{report['neo4j_sync_ms']['mean']:.2f}/"
        f"{report['neo4j_sync_ms']['p95']:.2f} ms per batch. "
        "Neo4j is not queried by E4 scoring.",
        "",
        "## Concurrent requests",
        "",
        "| Clients | Attempts | Scored | Temporal 409 | Other "
        "failures | Timeouts | Accepted P95 ms | Accepted "
        "req/s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["concurrent"]:
        lines.append(
            f"| {row['clients']} | "
            f"{row['requests']} | "
            f"{row['successes']} | "
            f"{row['expected_temporal_rejections']} | "
            f"{row['infrastructure_or_other_failures']} | "
            f"{row['timeouts']} | "
            f"{row['latency_ms'].get('p95', float('nan')):.2f} | "
            f"{row['requests_per_second']:.2f} |"
        )
    lines += [
        "",
        "All attempt and accepted latency distributions, "
        "including mean/P50/P90/P95/P99/min/max, "
        "are in results.json. Accepted-only latency can have "
        "selection bias when temporal "
        "rejections occur; rejection throughput is never "
        "counted as inference throughput.",
        "",
        "## Sustained ordered load",
        "",
        "| Offered req/s | Duration s | Achieved req/s | HTTP "
        "P95 ms | Scheduled P95 ms | Graph drain s | "
        "Failures/timeouts | Meets criterion |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in report["sustained"]:
        lines.append(
            f"| {row['offered_rps']:g} | "
            f"{row['elapsed_seconds']:.1f} | "
            f"{row['requests_per_second']:.2f} | "
            f"{row['latency_ms'].get('p95', float('nan')):.2f} | "
            f"{row['scheduled_latency_ms'].get('p95', float('nan')):.2f} | "
            f"{row['graph_drain']['drain_seconds']:.2f} | "
            f"{row['infrastructure_or_other_failures']}/{row['timeouts']} | "
            f"{row['sustainable_under_target']} |"
        )
    lines += [
        "",
        "Highest tested rate meeting every criterion: "
        f"**{report['maximum_observed_sustainable_rps']} req/s** "
        "(one transaction per request). Graph delivery can queue even while API "
        "acknowledgements remain fast. Projection policy and observed delivery lag "
        "must be reviewed separately. This finite offered-rate grid establishes "
        "an observed bound, not an exact maximum or a production guarantee.",
        "",
        "## Resources and integrity",
        "",
        "Docker CPU percent is sampled during workloads (100%=one logical CPU); "
        "cgroup memory.peak includes startup and is the kernel high-water mark. "
        "The API has a 2-CPU/2-GiB limit, Neo4j 1-CPU/1-GiB, PostgreSQL 1-CPU/512-MiB. "
        "Dashboard is running but has no interactive browser load.",
        "",
        "| Service | Peak MiB | Mean sampled CPU % | Max sampled CPU % | OOM kills |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, row in report["resources"]["services"].items():
        stats = row["sampled_cpu_percent"]
        mean_cpu = f"{stats['mean']:.2f}" if stats["count"] else "not collected"
        max_cpu = f"{stats['max']:.2f}" if stats["count"] else "not collected"
        lines.append(
            f"| {name} | "
            f"{row['cgroup_peak_memory_bytes'] / 2**20:.1f} | "
            f"{mean_cpu} | "
            f"{max_cpu} | "
            f"{row['cgroup_counters'].get('oom_kill', '?')} |"
        )
    issue = report.get("resource_collection_issue")
    if issue:
        lines += ["", issue]
        validation = report.get("resource_validation", {})
        if validation:
            cpu = validation["api_cpu"]
            lines += [
                "",
                "Separate corrected-parser validation: API CPU mean/max sampled "
                f"**{cpu['mean']:.2f}% / {cpu['max']:.2f}%**, "
                f"{cpu['count']} samples. This is a shorter workload in fresh "
                "databases, not a reconstruction of the main-run CPU maximum.",
            ]
    delivery = report.get("database_verification", {})
    if delivery:
        lines += [
            "",
            "## Persistence and asynchronous delivery",
            "",
            f"SQL transactions / unique IDs / predictions: "
            f"{delivery['transactions']} / {delivery['unique_transaction_ids']} / "
            f"{delivery['predictions']}; pending outbox: "
            f"{delivery['pending_batches']}.",
            "",
            "| Sustained phase | Mean graph delivery s | P95 s | Max s |",
            "|---|---:|---:|---:|",
        ]
        for row in delivery["projection_delivery_by_phase"]:
            if row["phase"].startswith("rate"):
                lines.append(
                    f"| {row['phase']} | {row['mean_seconds']:.2f} | "
                    f"{row['p95_seconds']:.2f} | {row['max_seconds']:.2f} |"
                )
        lines += [
            "",
            "Delivery lag uses SQL transaction-start timestamp to recorded Neo4j "
            "synchronization time. It includes queueing and projection; it is "
            "not the HTTP acknowledgement latency. Graph visibility does not "
            "meet a 100-ms target when that asynchronous path is included.",
        ]
    if report.get("observed_window_note"):
        lines += ["", report["observed_window_note"]]
    parity = report.get("parity", {})
    batch_parity = report.get("batch_parity", {})
    if "frozen_artifact_hashes" in report:
        lines += [
            "",
            "Frozen artifact hashes verified: "
            f"{len(report['frozen_artifact_hashes'])}; "
            f"changed artifacts: {report.get('changed_frozen_artifacts', [])}.",
        ]
    lines += [
        "",
        f"Bundle SHA-256: `{report['bundle_sha256']}`. Outer digest unchanged: "
        f"{report['bundle_integrity_preserved']}. Bundle loader also verifies member "
        "hashes, preprocessing contracts and checkpoint provenance before readiness.",
        "",
        f"Native versus HTTP-container parity: {json.dumps(parity, sort_keys=True)}.",
        "",
        "Native/container parity across all seven batch sizes: "
        f"{batch_parity.get('passed', 'pending')}. "
        "Per-batch differences are in results.json.",
        "",
        "## Limits and artifacts",
        "",
        "P99 from a small sequential sample is descriptive and statistically weak. "
        "Batch sizes run in fixed ascending order; history grows, and OS/thermal/cache "
        "effects are not controlled. Fresh volumes do not flush filesystem caches. "
        "Synthetic rows exercise one known card and many missing associations; "
        "they do not cover all-cardinality production populations. One host, no TLS, "
        "no WAN, no model promotion, no production load or long soak test. "
        "Concurrent error behavior is specific to the ordered-writer contract.",
        "",
        "Machine-readable samples: [results.json](results.json); "
        "component timings: [server-timings.jsonl](server-timings.jsonl). "
        "Charts: [latency and throughput](latency-throughput.png), "
        "[load and capacity](load-capacity.png), "
        "[component breakdown](stage-breakdown.png). "
        "Benchmark containers are stopped; isolated volumes are retained.",
        "",
    ]
    (destination / "report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    data = json.loads(args.results.read_text())
    data["parity"] = verify_parity(
        data, Path("artifacts/phase14/e4_inference_bundle.zip")
    )
    args.results.write_text(json.dumps(data, indent=2) + "\n")
    write_report(data, args.results.parent)
