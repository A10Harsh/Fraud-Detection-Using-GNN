# Phase 18 — Targeted serving performance optimization

This increment optimizes the existing ordered inference service and investigation projection. It preserves E4 arithmetic, frozen artifacts, complete tied groups, request idempotency, one SQL writer, one inference lock and restart replay. No model, schema, training dependency or infrastructure change is required.

## Implementation and trade-offs

- SQL transactions and predictions use one compiled bulk execute per table instead of per-row ORM objects and returned defaults. Original request groups, positions, server timestamps, predictions and the outbox still commit atomically. Batch IDs and model contracts remain unchanged. The 256-row API bound keeps statement parameters bounded.
- Health readiness counts only pending outbox entries; it no longer scans prediction averages/review statistics.
- SQL's existing unique idempotency index, transaction primary keys and outbox pending index remain in place. The leased writer connection already avoids per-request pool checkouts. The default bounded SQLAlchemy pool and pre-ping remain; adding connections cannot parallelize the ordered model and would not address the measured write path.
- Neo4j retains typed uniqueness constraints and `UNWIND`/`MERGE` writes, skipping empty association types. Per-request repeated entity hashes are cached without changing typed namespaces. Initial graph constraints/indexes are not initialized a second time after successful startup.
- Outbox claims keep `FOR UPDATE SKIP LOCKED`, original batch IDs and per-batch attempt/ack metadata. Up to ten claimed batches are combined into graph transactions capped at 1,024 transaction records and 4,096 associations. Dense groups are split so a merged graph write cannot multiply the prior single-request relation workload without a bound. Acknowledgments are recorded only after graph commit. Legacy score enrichment uses recorded SQL results, never inference.
- The worker drains again immediately after progress. A thread-safe event, set only after the scoring commit, wakes idle delivery. A 10 ms idle-wake coalescing window groups short bursts without delaying inference; existing backlogs drain continuously. Five-second polling remains a fallback for external requeue/recovery or lost hints; failures back off despite incoming events. Shutdown wakes an idle worker and waits for in-flight delivery.
- SQL acknowledgment loss after Neo4j success can replay a complete merged group. `MERGE` remains idempotent. Larger delivery groups hold SQL row locks across bounded graph work and can replay more rows on failure; they do not combine or change authoritative scoring transactions.
- Inference remains serialized through scoring and SQL commit. The service does not reorder independent HTTP producers or accept late tied groups. Smaller persistence work can shorten lock hold time, but cannot guarantee acceptance of concurrent out-of-order requests.

## Verification method

The retained pre-change image is `fraud-api:phase18-before-serving-optimization`. Both runs use the corrected [benchmark harness](phase_18_benchmarking.md), identical bundle, CPU/memory caps, deterministic invented rows, isolated fresh PostgreSQL/Neo4j volumes, ten warm-ups, fifty requests per batch size, five requests per concurrent client and thirty-second offered windows. Baseline rates are 0.5/1/1.5/2/3 requests/s; the optimized run also probes higher rates. Fixed ascending workloads and uncontrolled host/cache state limit causal inference; repeated paired trials and long soaks remain future work.

The saved original [benchmark](phase_18_performance.md) is historical context. A contemporary baseline rerun captures API CPU samples using the corrected parser and uses complete offered windows, making the paired comparison more consistent than comparing directly with that original run's sampling gaps.

No automatically repeated historical import, existing database attachment, DVC reproduction/commit or model refit is part of verification. Failure injection covers bulk SQL rollback, lost commit acknowledgment, graph outage, merged-group replay after SQL acknowledgment failure, bounded delivery, wake-up and failure backoff.

## Paired measurements

Observed on the local Linux ARM64 Docker environment with eight available logical CPUs and 8,217,341,952 bytes of Docker memory. API/Neo4j/PostgreSQL caps stayed at 2 CPU/2 GiB, 1 CPU/1 GiB and 1 CPU/512 MiB. Client stayed at 1 CPU/512 MiB. These are container-to-container HTTP measurements with cached images; host-published-port/TLS/WAN performance remains unverified.

| Metric | Contemporary baseline | Final coalesced runtime |
|---|---:|---:|
| Cold stack readiness, s | 30.46 | 30.49 |
| Model initialization, ms | 960.86 | 1024.66 |
| Single-row mean, ms | 5.43 | 6.11 |
| Single-row P95, ms | 8.67 | 8.52 |
| Single-row P99, ms | 10.07 | 13.02 |
| Batch-256 mean persistence, ms | 26.50 | 16.07 |
| Batch-256 P95 HTTP, ms | 105.95 | 53.80 |
| 3 req/s final graph drain, s | 15.65 | 0.01 |

Batch-256 persistence decreased **39.3%**, and its HTTP P95 decreased **49.2%**. Persistence includes ORM/binding/JSON/projection preparation and PostgreSQL commit, not just database wire time. Single-row P95 remains below the provisional 100 ms target; the small P95 difference is not a statistically established gain. Single-row mean and P99 regressed, and cold start/model loading showed no material improvement.

| Batch | Before P95 ms | After P95 ms | Before HTTP tx/s | After HTTP tx/s |
|---|---:|---:|---:|---:|
| 1 | 8.67 | 8.52 | 183.9 | 163.6 |
| 2 | 8.96 | 11.64 | 329.8 | 280.4 |
| 8 | 7.67 | 10.27 | 1245.7 | 1081.2 |
| 32 | 13.18 | 15.39 | 2680.2 | 3037.5 |
| 64 | 19.07 | 20.73 | 3989.6 | 4078.2 |
| 128 | 26.75 | 33.07 | 4876.4 | 4633.9 |
| 256 | 105.95 | 53.80 | 5121.2 | 5722.0 |

HTTP-phase burst throughput excludes asynchronous graph drain. Each measured batch is one complete tied-offset group. Multiple-offset batches require multiple model forward calls and were not separately performance-tested.

## Concurrent ordering and lock contention

| Clients | Before accepted/attempted | After accepted/attempted | Before P95 ms | After P95 ms |
|---|---:|---:|---:|---:|
| 1 | 5/5 | 5/5 | 6.90 | 8.78 |
| 5 | 19/25 | 23/25 | 23.34 | 38.57 |
| 10 | 45/50 | 45/50 | 48.65 | 83.68 |
| 20 | 91/100 | 84/100 | 104.66 | 214.85 |
| 50 | 222/250 | 196/250 | 254.89 | 359.11 |

Temporal 409 rejections were 48 before and 77 after. They are expected safeguards, not inference throughput or infrastructure errors. Arrival/scheduling order changes which requests succeed, so accepted event sets differ. At 50 clients, P95 service time outside scoring/persistence was 195.84 ms before and 279.95 ms after; this includes lock waiting, idempotency lookup and rollback-journal preparation. It is not an isolated lock timer.

Concurrency latency regressed against the contemporary baseline. Continuous projection adds work during bursts that the old sleeping worker deferred. The coalescing candidate reduced some contention compared with immediate wake-up, but did not solve serialized request queuing. No unsafe parallel inference, artificial rejection-based latency optimization or timestamp reordering was introduced. Independent producers still need an explicit upstream ordering/admission contract.

## Sustained capacity probes

Additional final-image probes retained the same warm-up, batch/concurrency prefix and caps, then tested 80/120/160/200 requests/s for 30 seconds each. The provisional criterion is: all requests succeed, scheduled-arrival P95 <100 ms, elapsed work <=105% of the offered window, and final graph drain <=5 s. Scheduled latency includes producer backlog.

| Offered req/s | Achieved req/s | Scheduled P95 ms | Graph drain s | Meets criterion |
|---|---:|---:|---:|---|
| 80 | 79.99 | 23.68 | 0.0026 | True |
| 120 | 119.99 | 14.41 | 0.0030 | True |
| 160 | 159.92 | 97.34 | 0.0030 | True |
| 200 | 174.07 | 4237.64 | 0.0032 | False |

The highest tested passing offered rate rose from **2 to 160 single-row requests/s**. At 160/s, scheduled P95 was only about 2.7 ms below the target, so it has little demonstrated margin; 120/s had substantially more headroom. At 200/s, all calls completed but the producer fell behind, so the performance criterion failed. P95 SQL-transaction-start-to-Neo4j-ack lag at 160/s was 20.48 ms. The old five-second delivery-cycle throttle is gone; ordered inference/commit/HTTP work now limits this tested workload. This is a finite local bound, not an exact maximum or production capacity guarantee.

## Resource observations

The table uses the exact matched rate grid, excluding extra capacity traffic. CPU percentages are whole-run samples including graph-drain/idle periods; 100% is one logical CPU. Faster completion shortens those periods, so higher mean utilization does not imply more total CPU work. Cgroup peaks include startup and page-cache effects; they are not isolated code-attributable memory savings.

| Service | Before peak MiB | After peak MiB | Before mean/max CPU % | After mean/max CPU % |
|---|---:|---:|---:|---:|
| api | 880.5 | 735.9 | 8.94/85.22 | 12.08/134.46 |
| postgres | 224.7 | 178.0 | 2.32/14.40 | 1.82/21.19 |
| neo4j | 938.2 | 682.0 | 6.19/102.58 | 10.58/103.03 |
| dashboard | 118.5 | 93.0 | 2.28/21.07 | 2.30/19.04 |
| client | 42.8 | 42.6 | 1.49/14.31 | 1.20/20.71 |

API cumulative cgroup CPU time was 56.29 s before and 25.69 s after, including startup/health checks. No OOM kills were observed. Neo4j retains a 1 GiB cap; dense association workloads and larger histories need separate capacity tests.

## Verification, limitations and evidence

- Final live isolated suite: **75 passed, zero skipped**. It covers PostgreSQL migration/writer lease, bulk atomic rollback, loss of commit acknowledgment, bounded/legacy outbox delivery, merged replay after SQL acknowledgment failure, Neo4j uniqueness/index use, historical-import compatibility with invented fixtures, wake-up, lost hints and failure backoff.
- Final private Docker recovery passed complete down/up, frozen E4 restart replay, exact retry without duplicates, all five dashboard pages and all six graph modes. The two synthetic recovery rows remained unchanged.
- Both paired runs and final capacity probes passed native/container numerical parity for every batch size. The 32-request ordered response prefix is exactly equal before/after. All 43 frozen bundle/checkpoint hashes match; no model arithmetic, threshold, schema, training/container lock or native startup-script change occurred.
- Before/after matched SQL counts were 25182/25153 transactions, each matching unique IDs and predictions, with zero pending outbox entries. The count difference comes from temporal rejections. All benchmark phases had zero infrastructure errors and zero timeouts.
- Focused regression: **48 passed, four optional live gates skipped**; those gates passed in the separate 75-test live run. Existing native PostgreSQL still has two transactions/predictions at revision `0015_backend`; the original Neo4j container remained stopped with exit code 0.
- Ruff, formatting, scoped pre-commit, Actionlint and whitespace checks passed. Full repository owner checks and hosted CI remain pending. The live CI job now includes the new serving optimization tests.
- The immediate-wake candidate and its data remain retained (`after/`, `after-matched/`, image `fraud-api:phase18-serving-immediate`). Its first 0.5/s window had a 132.06 ms scheduled-P95 spike; that failure was not discarded. The final candidate was rerun with 10 ms coalescing and matching resources.
- Fifty sequential samples give weak extreme-tail estimates; five requests per concurrency client are brief bursts. Runs are fixed-order, not randomized repeated trials; host thermal/cache state is uncontrolled. One known card and many missing associations do not represent production cardinality. No long soak, TLS/WAN or AMD64 measurements establish production readiness.

Raw results: [before](../artifacts/phase18/serving-optimization/before/results.json), [matched after](../artifacts/phase18/serving-optimization/after-coalesced-matched/results.json), [capacity after](../artifacts/phase18/serving-optimization/after-coalesced-capacity/results.json), [comparison](../artifacts/phase18/serving-optimization/final-comparison/comparison.json). Figure: [before/after latency, graph drain and persistence](../artifacts/phase18/serving-optimization/final-comparison/before-after.png). These ignored local artifacts contain synthetic benchmark observations, not restricted datasets or model weights.

## Repeat commands

```bash
docker compose --env-file .env.compose.example build --build-arg UV_OFFLINE=true api
.venv/bin/python scripts/benchmark_e4.py \
  --output artifacts/phase18/serving-repeat \
  --warmup 10 --repetitions 50 --concurrent-requests 5 \
  --duration 30 --rates 0.5 1 1.5 2 3
.venv/bin/python scripts/benchmark_e4.py \
  --output artifacts/phase18/serving-capacity-repeat \
  --warmup 10 --repetitions 50 --concurrent-requests 5 \
  --duration 30 --rates 80 120 160 200
.venv/bin/python scripts/compare_serving_benchmarks.py \
  artifacts/phase18/serving-optimization/before/results.json \
  artifacts/phase18/serving-repeat/results.json \
  --output artifacts/phase18/serving-repeat-comparison
```

Benchmarks create unique projects and stop their own containers, retaining volumes. Existing databases/imported graph, frozen artifacts, native startup scripts and DVC locks were preserved. No retraining, DVC reproduction/commit, Git commit/push or deployment occurred. The scope ends at Phase 18; no deferred phase was started.
