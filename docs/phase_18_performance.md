# Phase 18 — Local frozen E4 performance

Observed 2026-12-28T12:16:07Z on macOS-27.3-arm64-arm-64bit. Linux ARM64 Docker, one API worker, CPU-only E4. A separate client container has a 1-CPU/512-MiB limit and uses the existing internal frontend network. These measurements do not establish production capacity.

## Method and acceptance criteria

Fresh uniquely named Compose project and PostgreSQL/Neo4j volumes; no pre-existing database is attached. Frozen bundle is mounted read-only. Images are already present: cold start excludes build/pull and does not flush the host page cache. Full readiness includes migrations and dashboard health.

10 ordered warm-up requests; 50 new requests per batch size; each batch is one complete tied-timestamp group, later than all prior history. Deterministic invented amounts and card1=1000 exercise frozen/dynamic history. No restricted rows are printed or exported. All successes are new scoring, not idempotency-cache hits. HTTP includes validation, writer queue, preprocessing, sampling, model, calibration, SQL commit and response transfer.

Provisional single-transaction target: P95 HTTP latency <100 ms with one client and warm model. A tested offered rate is called sustainable only when all new requests succeed, scheduled-arrival P95 <100 ms, elapsed work fits within 105% of the offered duration and the Neo4j outbox drains within 5 s. Scheduled latency includes producer backlog to avoid hiding overload. This is a bounded test criterion, not a long-term stability proof.

Concurrent clients allocate increasing offsets but transport/worker scheduling can reorder arrivals. Temporal 409 rejections remain separate from failures and are excluded from successful throughput. Server history updates and PostgreSQL writer safeguards remain serialized.

## Startup

- Cold Compose readiness: 30.66 s.
- E4 initialization/load: 1108.67 ms.
- Runtime construction: 2828.26 ms.
- API process entry to constructed runtime: 5187.51 ms.

## Sequential inference

| Batch | N | Mean ms | P50 | P90 | P95 | P99 | Min | Max | Req/s | Tx/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 50 | 6.60 | 6.18 | 8.08 | 9.31 | 11.82 | 4.75 | 13.16 | 151.29 | 151.29 |
| 2 | 50 | 5.37 | 5.16 | 5.44 | 5.55 | 11.04 | 4.80 | 15.67 | 185.89 | 371.78 |
| 8 | 50 | 7.74 | 6.85 | 9.65 | 9.74 | 17.57 | 5.79 | 24.53 | 129.02 | 1032.14 |
| 32 | 50 | 10.22 | 10.02 | 10.63 | 11.31 | 13.55 | 9.60 | 15.37 | 97.60 | 3123.25 |
| 64 | 50 | 20.64 | 15.26 | 21.64 | 27.29 | 127.62 | 14.43 | 216.39 | 48.32 | 3092.68 |
| 128 | 50 | 26.72 | 24.69 | 27.27 | 28.83 | 69.77 | 23.38 | 103.29 | 37.30 | 4774.44 |
| 256 | 50 | 52.43 | 42.36 | 64.48 | 111.24 | 169.56 | 41.23 | 219.77 | 19.01 | 4866.57 |

Single-transaction target: **PASS**. Throughput above covers the active HTTP phase; asynchronous graph drain is reported separately and excluded from that denominator.

## Component timing

Timing wrappers are mounted only for this benchmark; production source, thresholds and algorithms are unchanged. Timers use wall time and add some overhead. Feature/entity and graph sampling timers accumulate per group; forward time encloses the model forward call only. Persistence covers ORM staging, investigation payload construction and PostgreSQL commit after scoring, so it is not pure database wire time. Nested timings must not be added to inclusive score/service timings.

| Batch | Features mean ms | Entity lookup | In-memory graph extraction | Forward | Persistence |
|---|---:|---:|---:|---:|---:|
| 1 | 0.021 | 0.016 | 0.117 | 2.589 | 1.561 |
| 2 | 0.023 | 0.022 | 0.122 | 2.369 | 1.262 |
| 8 | 0.054 | 0.063 | 0.237 | 2.935 | 2.186 |
| 32 | 0.123 | 0.162 | 0.421 | 3.125 | 4.063 |
| 64 | 0.244 | 0.335 | 0.844 | 4.179 | 11.438 |
| 128 | 0.448 | 0.632 | 1.619 | 5.828 | 13.496 |
| 256 | 0.865 | 1.206 | 3.130 | 9.119 | 30.767 |

Investigation Neo4j neighborhood HTTP mean/P95: 59.08/104.28 ms. Asynchronous Neo4j projection mean/P95: 21.20/57.25 ms per batch. Neo4j is not queried by E4 scoring.

## Concurrent requests

| Clients | Attempts | Scored | Temporal 409 | Other failures | Timeouts | Accepted P95 ms | Accepted req/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5 | 5 | 0 | 0 | 0 | 8.47 | 157.15 |
| 5 | 25 | 24 | 1 | 0 | 0 | 33.44 | 171.23 |
| 10 | 50 | 44 | 6 | 0 | 0 | 50.71 | 189.12 |
| 20 | 100 | 92 | 8 | 0 | 0 | 133.21 | 172.56 |
| 50 | 250 | 214 | 36 | 0 | 0 | 431.94 | 130.37 |

All attempt and accepted latency distributions, including mean/P50/P90/P95/P99/min/max, are in results.json. Accepted-only latency can have selection bias when temporal rejections occur; rejection throughput is never counted as inference throughput.

## Sustained ordered load

| Offered req/s | Duration s | Achieved req/s | HTTP P95 ms | Scheduled P95 ms | Graph drain s | Failures/timeouts | Meets criterion |
|---|---:|---:|---:|---:|---:|---:|---|
| 0.5 | 28.0 | 0.54 | 30.93 | 35.61 | 2.16 | 0/0 | True |
| 1 | 29.0 | 1.03 | 27.39 | 31.76 | 1.32 | 0/0 | True |
| 1.5 | 29.4 | 1.53 | 28.30 | 33.36 | 1.11 | 0/0 | True |
| 2 | 29.5 | 2.03 | 27.53 | 32.56 | 1.10 | 0/0 | True |
| 3 | 29.7 | 3.03 | 28.86 | 33.27 | 16.07 | 0/0 | False |

Highest tested rate meeting every criterion: **2.0 req/s** (one transaction per request). The existing worker projects at most ten batches per five-second cycle; graph backlog can grow even while API acknowledgements remain fast. This finite offered-rate grid establishes an observed bound, not an exact maximum or a production guarantee.

## Resources and integrity

Docker CPU percent is sampled during workloads (100%=one logical CPU); cgroup memory.peak includes startup and is the kernel high-water mark. The API has a 2-CPU/2-GiB limit, Neo4j 1-CPU/1-GiB, PostgreSQL 1-CPU/512-MiB. Dashboard is running but has no interactive browser load.

| Service | Peak MiB | Mean sampled CPU % | Max sampled CPU % | OOM kills |
|---|---:|---:|---:|---:|
| api | 701.4 | not collected | not collected | 0 |
| postgres | 173.8 | 2.46 | 21.42 | 0 |
| neo4j | 724.3 | 6.63 | 99.42 | 0 |
| dashboard | 93.0 | 2.31 | 22.31 | 0 |
| client | 60.2 | 2.85 | 35.70 | 0 |

Main-run API CPU samples were skipped due to Docker ANSI prefixes; peak memory/cgroup counters intact. Corrected parser and separate resource-validation run.

Separate corrected-parser validation: API CPU mean/max sampled **9.15% / 69.18%**, 478 samples. This is a shorter workload in fresh databases, not a reconstruction of the main-run CPU maximum.

## Persistence and asynchronous delivery

SQL transactions / unique IDs / predictions: 25179 / 25179 / 25179; pending outbox: 0.

| Sustained phase | Mean graph delivery s | P95 s | Max s |
|---|---:|---:|---:|
| rate0.5 | 2.94 | 4.94 | 5.02 |
| rate1.0 | 2.53 | 4.93 | 4.99 |
| rate1.5 | 2.63 | 4.83 | 5.01 |
| rate2.0 | 2.91 | 5.10 | 5.37 |
| rate3.0 | 10.42 | 17.48 | 18.92 |

Delivery lag uses SQL transaction-start timestamp to recorded Neo4j synchronization time. It includes queueing and projection; it is not the HTTP acknowledgement latency. Graph visibility does not meet a 100-ms target when that asynchronous path is included.

Main-run offered windows ended on the final response (28.0–29.7 s for nominal 30 s); corrected runner includes the final idle slot. Latencies and active-phase rates are unchanged observations.

Frozen artifact hashes verified: 43; changed artifacts: [].

Bundle SHA-256: `abb87d650bb4d144e45158baa27b3c51014b6b43d393cfde0059ac0f47224bc5`. Outer digest unchanged: True. Bundle loader also verifies member hashes, preprocessing contracts and checkpoint provenance before readiness.

Native versus HTTP-container parity: {"max_probability_difference": 1.4901161193847656e-08, "max_raw_difference": 2.384185791015625e-07, "passed": true, "review_flags_match": true, "rows": 32, "tolerance": 1e-06}.

Native/container parity across all seven batch sizes: True. Per-batch differences are in results.json.

## Limits and artifacts

P99 from a small sequential sample is descriptive and statistically weak. Batch sizes run in fixed ascending order; history grows, and OS/thermal/cache effects are not controlled. Fresh volumes do not flush filesystem caches. Synthetic rows exercise one known card and many missing associations; they do not cover all-cardinality production populations. One host, no TLS, no WAN, no model promotion, no production load or long soak test. Concurrent error behavior is specific to the ordered-writer contract.

Machine-readable samples: [results.json](../artifacts/phase18/benchmark/results.json); component timings: [server-timings.jsonl](../artifacts/phase18/benchmark/server-timings.jsonl). Charts: [latency and throughput](../artifacts/phase18/benchmark/latency-throughput.png), [load and capacity](../artifacts/phase18/benchmark/load-capacity.png), [component breakdown](../artifacts/phase18/benchmark/stage-breakdown.png). Benchmark containers are stopped; isolated volumes are retained.

## Bottlenecks, verification and repeat command

- API acknowledgements met the provisional one-client single-row target. At 20/50 concurrent clients, accepted P95 rose to 133.21/431.94 ms; temporal rejections also increased. Independent producers need an approved ordering/admission strategy before this load pattern could be treated as reliable ingestion.
- For batch 256, mean persistence (30.77 ms, including ORM/JSON/projection preparation and commit) exceeded model forward (9.12 ms). The measurements do not distinguish Python serialization cost from SQL/network wait inside that persistence span.
- The largest HTTP burst reached 4,866.57 scored transactions/s at batch 256. Including that phase's graph drain lowers its observed completion throughput to approximately 476 transactions/s. Neither value is a long-soak capacity guarantee.
- At 3 single-row requests/s, all API requests succeeded but final graph draining took 16.07 s and P95 delivery lag reached 17.48 s. At 2/s, P95 delivery lag was 5.10 s. The ten-batches-per-five-seconds policy is the principal observed full-stack throughput constraint; synchronization costs can make a long-run rate of exactly 2/s unstable.
- Primary-run kernel peaks: API 701.4 MiB, Neo4j 724.3 MiB, PostgreSQL 173.8 MiB. No OOM kills occurred. Sampled CPU from the shorter validation is separate from the primary run and includes idle/drain periods.

Focused verification: **20 tests passed**, including ANSI-prefixed Docker CPU statistics, chronology, complete tied groups, instrumentation semantics, error categories and existing container contracts. Ruff, formatting, scoped pre-commit and whitespace checks passed. Both execution runs completed; all seven batch parity checks passed, and all 43 original frozen bundle/checkpoint hashes matched. The supplemental run verified 5,021 unique SQL transactions/predictions and matching Neo4j transaction nodes/relationships, with no pending outbox. Main SQL verification found 25,179 unique rows and matching predictions. Existing native SQL remains at two transactions/predictions and Alembic revision `0015_backend`.

The initial host-loopback generator failed with `ConnectError` despite Compose health; those failed-run results are retained separately. These are internal-network HTTP measurements, not host-published-port, TLS or WAN latency. The main run's Docker ANSI parsing gap was corrected and separately validated; the main API CPU maximum remains unavailable. Host/container two-second clock probes agreed with monotonic elapsed time; per-phase monotonic durations, rather than overall host telemetry span, are used for throughput. No whole-session throughput is claimed. Fifty sequential samples and short offered windows do not establish reliable extreme tails or indefinite sustainability.

The corrected runner includes the full offered window, captures every service's CPU rows, verifies hashes, records SQL/graph counts and automatically checks native/container parity for all batch sizes. Repeat with:

```bash
.venv/bin/python scripts/benchmark_e4.py \
  --output artifacts/phase18/benchmark-repeat \
  --warmup 10 --repetitions 50 --concurrent-requests 5 \
  --duration 30 --rates 0.5 1 1.5 2 3
```

See [benchmark methodology](phase_18_benchmarking.md) for implementation and safeguards. Raw observations are ignored local artifacts, generated by the command above; they are not embedded restricted model/data assets. No training, threshold change, DVC reproduction/commit, Git commit/push or deployment occurred. Existing volumes and native startup scripts were preserved; benchmark containers were stopped and their isolated volumes retained. Hosted CI and owner-wide checks remain pending.
