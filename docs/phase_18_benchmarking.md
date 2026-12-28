# Phase 18 — Reusable frozen E4 runtime benchmark

The runner benchmarks the existing optimized CPU API image with actual FastAPI, PostgreSQL and Neo4j. It creates a unique `fraud-e4-bench-*` Compose project, mounts the frozen bundle read-only, and never attaches existing database volumes. The owner retained five dashboard pages. This benchmark does not promote E4 or change its operating threshold.

## Run

From the repository root with the existing locked native environment and local ARM64 images available:

```bash
.venv/bin/python scripts/benchmark_e4.py \
  --output artifacts/phase18/benchmark \
  --warmup 10 --repetitions 50 --concurrent-requests 5 \
  --duration 30 --rates 0.5 1 1.5 2 3
```

The serving images need no additional dependency or rebuild. `docker/benchmark_server.py` is mounted only into the benchmark API. A separate 1-CPU/512-MiB client container uses the existing internal frontend network, CPU API image, and read-only benchmark scripts/API-key mount. It cannot access database credentials. Default loopback ports 28000/28001 must be free; `--port` changes the pair.

Each run stops its own containers and retains the isolated volumes for inspection. Do not use volume pruning or `down -v` as part of normal verification. A failed startup or interrupted run also attempts scoped cleanup. Existing shared services are not started or stopped.

## Workloads and safeguards

- Deterministic invented transaction fields, fixed ID namespace, monotonically increasing raw offsets and unique idempotency keys. No labels or private rows are exported.
- Each request contains one complete tied-offset group. The next group is strictly later. Batches use 1, 2, 8, 32, 64, 128 and 256 rows. One row uses `/predictions`; larger groups use `/predictions/batch`.
- Warm-up advances real model state. Every measured success is a new prediction and SQL commit, never a cached idempotency response. State grows during the fixed ascending-size sequence.
- Concurrent closed-loop clients use 1, 5, 10, 20 and 50 independent HTTP tasks. Arrival order can differ from allocated offset order. Temporal 409 rejections are expected safeguards, separately counted and excluded from inference throughput. Rejected rows are not retried with changed timestamps.
- Sustained ordered ingestion has one outstanding request and deterministic offered arrivals. Scheduled-arrival latency includes producer backlog; HTTP latency alone would hide queueing under overload. The runner stops increasing load if ingestion exceeds twice the scheduled duration or graph draining times out.
- The original one-worker API lock, PostgreSQL advisory lease, model RNG, complete-group checks and asynchronous outbox worker remain unchanged. No concurrency bypass or graph-state fork is used.

## Timings and acceptance

Provisional single-row target: **P95 HTTP latency below 100 ms**, one client, warm model, synthetic known-card workload, SQL commit included. The sequential sample must have no failed requests. This target does not apply to every batch size or concurrency level.

For a tested sustained rate to pass, all requests must score successfully; scheduled-arrival P95 must remain below 100 ms; elapsed work must fit within 105% of the scheduled duration; and Neo4j must drain within 5 seconds. This is a finite local observation, not proof of long-term stability or an exact capacity limit.

Per-request mean/P50/P90/P95/P99/min/max, success throughput, error/timeout rates and temporal-rejection counts are saved in JSON. Internal wrappers separately time feature transforms, entity lookups, bounded temporal graph sampling, pure model forward, inclusive scoring and SQL persistence. Persistence includes ORM staging, graph-projection payload construction and commit; it is not pure database wire time. Nested inclusive stages must not be summed together.

Neo4j projection timing and neighborhood HTTP timing are separate: E4 samples its immutable/in-memory graph and never queries Neo4j for scoring. The original baseline delivered ten outbox batches per five-second cycle. The [serving optimization](phase_18_serving_optimization.md) adds commit wake-up and continuous bounded draining; asynchronous investigation backlog remains part of the sustainable-load criterion.

Cold start means a fresh Compose project with empty database volumes and cached images; host filesystem caches are not flushed. Model initialization and runtime construction are timed separately from full stack health. Docker CPU samples cover load and graph-drain intervals; Linux `memory.peak` captures startup and workload high-water memory. The client has its own resource measurements.

## Outputs and limitations

Results are ignored under the selected output directory:

- `results.json`: raw request samples, percentiles, startup, resource counters, model/bundle identity, parity and acceptance results.
- `server-timings.jsonl`: metadata-only component and Neo4j timings; no input features or credentials.
- `latency-throughput.png`, `load-capacity.png`, `stage-breakdown.png`: standalone charts.
- `report.md`: concise measured report, regenerated from the actual results.

The runner replays the first ordered HTTP groups natively to check numerical parity (absolute tolerance 1e-6 and identical flags), fingerprints the bundle/checkpoints, and verifies integrity after execution. The bundle loader also validates member hashes and provenance before readiness. No DVC stage or artifact is rewritten.

Fifty observations give a weak empirical P99 estimate; five requests per concurrency client are bounded burst evidence. Fixed ascending batch order, growing history, host thermal/cache state, one known card with many missing associations, finite-duration loads and container bridge networking limit interpretation. No TLS, WAN, multi-host, production-cardinality or long soak results are implied.

An initial host-loopback load attempt failed with `ConnectError` despite healthy containers; its report is retained under `artifacts/phase18/benchmark-failed-host/`. The executed benchmark uses the internal client and does not establish host-published-port performance. The [closure review](phase_18_closure.md) corrected frontend bridge reachability and verified host health endpoints. Historical benchmark latencies remain container-to-container observations; host-port performance has not been benchmarked.

See [Phase 18 containers](phase_18_containers.md), [runtime dependency optimization](phase_18_runtime_optimization.md), and the measured [performance report](phase_18_performance.md).
