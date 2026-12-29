# Model and serving results

The figures below are regenerated from [reviewed aggregate metrics](assets/data/portfolio-metrics.json). They describe distinct periods and workloads; no new model fitting, threshold tuning or held-out analysis was performed for the portfolio. See the [evidence inventory](portfolio_evidence.md) for source hashes and measurement boundaries.

## Four-model comparison

![Average precision and precision/recall trade-offs for four models on the final validation subset](assets/charts/model-comparison.svg)

All four models use the same last **29,527 validation rows**, including 981 frauds. Earlier consecutive subsets fit calibration and choose the operating point. Threshold-dependent results use each model's independently selected threshold, rather than equal thresholds or equal final-period FPR.

| Model | AP | ROC-AUC | Precision | Recall | Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| XGBoost | **0.29386** | **0.81908** | 0.43350 | **0.26911** | **0.02756** |
| E1 HGNN | 0.23078 | 0.79239 | 0.42916 | 0.21305 | 0.02857 |
| E3 AGAEP BCE | 0.25571 | 0.79925 | 0.45359 | 0.21916 | 0.02798 |
| E4 AGAEP Focal | 0.26293 | 0.79438 | **0.47143** | 0.23547 | 0.02785 |

XGBoost leads AP, ROC-AUC and recall. E4 has the highest AP among these graph models and higher precision at its selected operating point, but that does not establish overall superiority. XGBoost's final FPR/review rate exceeded the hypothetical limits selected on the middle period; E4 remained within them on this final-validation subset. The illustrative alert/miss costs are not institution-approved economics. [Full comparison and assumptions](phase_9bc_comparative_evaluation.md).

## Frozen E4 held-out limits

![E4 held-out false-positive and review rates exceeding the frozen operating limits](assets/charts/heldout-operating-limits.svg)

The separate **88,581-row held-out period** contained 3,083 frauds. Frozen E4 achieved AP **0.26739**, ROC-AUC **0.76553**, precision **0.39939**, recall **0.25300**, Brier **0.02916** and ten-bin ECE **0.00597**. It detected 780 frauds and missed 2,303, with 1,173 false alerts.

FPR **1.372%** and review rate **2.205%** breached frozen **1% / 2%** operating limits. The wider provisional validation-policy targets are different from those limits. These results were not used to change the threshold, calibrator or checkpoint. E4 remains an experimental intended candidate, not a champion or production-approved model. [Held-out method and failures](phase_9d_heldout_evaluation.md).

## Serving latency and offered load

![Matched batch/concurrency latency and separate final-image offered-load probe](assets/charts/serving-performance.svg)

Measurements used the actual frozen E4 bundle, FastAPI, PostgreSQL and Neo4j on local M2/Linux ARM64 Docker. API caps were 2 CPU/2 GiB; Neo4j 1 CPU/1 GiB; PostgreSQL 1 CPU/512 MiB. Ten warm-ups preceded 50 requests per batch size. Concurrency used five requests per client. Offered-load windows lasted 30 seconds.

| Matched-workload metric | Before | After |
| --- | ---: | ---: |
| Single-row mean, ms | 5.43 | 6.11 |
| Single-row P95, ms | 8.67 | 8.52 |
| Single-row P99, ms | 10.07 | 13.02 |
| Batch-256 HTTP P95, ms | 105.95 | 53.80 |
| 50-client accepted HTTP P95, ms | 254.89 | 359.11 |
| Cold stack readiness, s | 30.46 | 30.49 |
| Model initialization, ms | 960.86 | 1024.66 |

The batch-256 gain is observed alongside worse single-row mean/P99 and concurrent P95. The small single-row P95 difference is not statistically established as an improvement. Accepted event sets differ under concurrent arrival: temporal 409 safeguards rejected 48 requests before and 77 after across all concurrency levels. At 50 clients, accepted requests were 222/250 before and 196/250 after. Both matched runs reported zero infrastructure failures/timeouts.

The separate capacity probe passed the defined criterion at 80, 120 and **160 offered requests/s**. At 160/s, achieved throughput was **159.92 requests/s** and scheduled-arrival P95 **97.34 ms**, with little margin below the provisional 100 ms target. At **200/s**, achieved rate was **174.07/s** and scheduled P95 **4,237.64 ms**: all calls completed, but queueing failed the criterion. This is a finite local observation, not an exact maximum or production capacity guarantee.

HTTP response latency excludes asynchronous graph completion. Scheduled latency includes producer backlog. Passing the offered-load criterion also required successful requests, elapsed work ≤105% of the window and final graph drain ≤5 s. [Benchmark definitions](phase_18_benchmarking.md) · [complete optimization report](phase_18_serving_optimization.md).

## Persistence and graph projection

![Batch persistence reduction and final asynchronous graph drain in the matched 3 requests/s workload](assets/charts/persistence-and-projection.svg)

Batch-256 mean persistence decreased **26.50 → 16.07 ms** (39.3%). Its span includes Python preparation, binding/JSON/projection work and SQL commit. Final graph drain after 3 requests/s decreased **15.65 s → 0.01165 s** with bounded merged delivery and commit wake-up. The graph panel uses a logarithmic axis. Neither number is an isolated SQL/network timer or a claim of distributed atomicity.

The implementation retains one ordered inference writer, request-level SQL atomicity, strict tied-offset handling, persistent idempotency and replayable MERGE projection. Faster delivery introduces concurrent background work and did not solve burst queueing. [Failure/recovery coverage](phase_18_closure.md).

## Resource observations

![Whole-run cgroup memory peaks and cumulative CPU seconds before and after optimization](assets/charts/resource-observations.svg)

API cgroup peak memory was **880.5 → 735.9 MiB**; cumulative CPU time **56.29 → 25.69 s**. Peaks include startup/page cache, while counters include startup, health checks, graph drain and idle periods. The faster run has a shorter total duration, so these values do not establish isolated code-attributable resource savings. The matched runs reported no OOM kills.

Runtime dependency optimization separately reduced API content from **355,828,321 to 256,294,786 bytes** (28.0%). Docker's displayed disk usage changed 1.72 → 1.25 GB; these are different size definitions, not host-space reclamation. Startup and latency did not improve in those single dependency-only observations. [Dependency decisions and measurements](phase_18_runtime_optimization.md).

## Reproduce the public charts

The generator reads only the tracked aggregate export, not datasets, prediction Parquets, bundles or databases. It writes SVG/PNG pairs and a [manifest](assets/charts/manifest.json) containing source/generator/output hashes and renderer versions. Existing EDA dependencies provide Matplotlib and NumPy; no new dependency or lock change is required.

```bash
MPLCONFIGDIR=/tmp/fraud-portfolio-mpl uv run --no-sync python scripts/build_portfolio_charts.py
```

Chart reproduction is not model or benchmark reproduction. Original private source paths/hashes remain in the public evidence export; full local reports also contain information deliberately omitted from the public snapshot. Use the existing [matched benchmark commands](phase_18_serving_optimization.md#repeat-commands) only when a new isolated performance run is explicitly intended.

## Limits and integrity

The benchmark used one known card and many missing associations, fixed workload order, short bursts/windows and uncontrolled cache/thermal state. No long soak, WAN/TLS, production-cardinality or AMD64 load results are available. Fifty sequential samples give weak extreme-tail estimates. Synthetic graph structure is not evidence of actual fraud rings.

Recorded numerical checks matched the 32-request Linux before/after prefix exactly; native/container maximum raw difference was **2.384e-7**, with probability differences below **1e-6** and identical review flags. All 43 frozen hashes matched the recorded closure baseline. These checks establish bounded parity, not universal future-feed equivalence. Model risks, held-out failures and unfixed image vulnerabilities remain open; formal Phases 10–13 and monitoring Phase 17 remain deferred.
