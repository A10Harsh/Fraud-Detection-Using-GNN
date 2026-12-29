# Phase 18 closure assessment

This is the historical Phase 18 closure record from 2026-12-28. Later owner Git operations and the [portfolio documentation](index.md) do not rewrite that verification history or close its open risks. The [gallery](application_gallery.md) adds subsequent actual-browser checks and a disclosed renderer limitation.

## Decision and scope

Reviewed on 2026-12-28 on `feature/phase-18-docker-cicd`, against base commit `f44d1a8` (Phase 16). Phase 18 is implemented locally and suitable for an owner-reviewed PR after the pending checks below. This is **conditional implementation closure**, not production approval or security-risk acceptance. No commit, push, registry publication, deployment, retraining or DVC refresh was performed.

| Original scope | Observed implementation and remaining gate |
| --- | --- |
| 18A Dockerization | Separate multi-stage API/dashboard images, locked CPU dependencies, non-root users, health checks, bounded resources, external read-only E4 bundle. ARM64 built and exercised; AMD64 configured in CI, not locally executed. |
| 18B Compose | PostgreSQL/Neo4j persistent project volumes, private data network, controlled Alembic job, synthetic/private/external configurations and optional private MLflow. No automatic historical import. Corrected host networking verified. |
| 18C CI | Ruff, Pytest, live PostgreSQL/Neo4j, Alembic, native ARM64/AMD64 builds, scans and synthetic E2E configured. Workflow syntax passed locally; hosted results unobserved. |
| 18D GHCR | Protected, opt-in publishing after successful CI, immutable SHA/version references, exact-image scans and least-privilege credentials. Execution mocked locally; nothing published. |
| 18E Deployment readiness | Main-only manual protected workflow, digest validation, backup acknowledgement, health checks and application-image rollback. Remote rehearsal, environment protections, HTTPS and identity controls remain owner gates. |
| 18F Verification | Frozen E4, SQL/graph integration, five retained pages, six graph modes, scoring/review, idempotency and persistent recreation passed locally. Load evidence and its limits are linked below. |
| 18G Documentation | [Container operations](phase_18_containers.md), [runtime dependencies](phase_18_runtime_optimization.md), [benchmark method](phase_18_benchmarking.md) and [serving optimization](phase_18_serving_optimization.md) describe the final scope. |

## Review findings and corrections

1. **Host connectivity:** an `internal: true` frontend bridge made published loopback endpoints unreachable on the tested Docker Desktop. The frontend now uses a regular bridge; databases remain on the private internal network without host ports. API and dashboard ports still bind only `127.0.0.1`. The frontend permits outbound traffic; it is not an egress firewall. Before/after host probes are retained in `artifacts/phase18/closure/`.
2. **Rollback:** implicit Compose dependencies could rerun Alembic or recreate database services during rollback. Deployment now checks existing databases, explicitly runs the candidate migration once, and starts/rolls back only API/dashboard with `--no-deps`. It verifies authenticated graph access and atomically records selected digests. Metadata failure also triggers rollback. There is no schema downgrade; backward-compatible migrations and verified backups are mandatory.
3. **Publication:** rebuilding after CI scans did not establish that published binaries had been scanned. Publishing now stages and scans all missing architecture children before its first push, then pushes those exact images without rebuilding. Existing SHA manifests are rescanned for both architectures before reuse. Registry failures fail closed; version tags cannot replace another digest. Partial registry failures can leave immutable children; retries reuse their digests. Signed provenance/attestations remain a future gate.
4. **Secrets:** file loading preserves intentional password whitespace and reserved characters while removing line endings. Existing secret sets must be regular, owner-owned files, never symlinks. No secret was rotated or printed. Local Compose secrets are bind-mounted files protected by an owner-only directory; Docker administrators retain access.
5. **Scan policy:** malformed/empty Trivy results without package targets fail closed. CRITICAL and fixable HIGH findings block. Unfixed HIGH findings are reported and remain open; policy success is not approval to accept them.
6. **Cleanup:** removed five ignored, one-off inventory/parity/review/report helper scripts. Their paths/hashes are recorded in `closure/cleanup-manifest.json`. Benchmark results, logs, figures and four source snapshots used to explain benchmark candidates remain intact. No images, volumes or historical data were pruned.

The implementation retains separate inference, SQL persistence and asynchronous graph projection responsibilities. No additional infrastructure or serving optimization was added during closure review.

## Dashboard decision

The base Phase 16 commit already has five pages: **Overview, Graph Explorer, Fraud Prediction, Transactions and Review Queue**. The owner explicitly removed Model Performance and later confirmed keeping five pages. The Phase 18 diff does not remove navigation; Overview remains. All six graph exploration modes remain covered.

The authenticated backend `/dashboard/performance` interface and frozen offline evaluation evidence remain in the native application. Lean serving images intentionally omit restricted offline evaluation files and their Polars/scikit-learn dependencies; that endpoint reports unavailable with a reason there. This is a documented packaging limitation, not loss of inference, graph or review functionality. The historical six-page result in [Phase 16](phase_16_dashboard.md) predates the owner's removal.

## Persistence and chronological safeguards

- The application uses one writer, a process lock and a PostgreSQL writer lease. It does not parallelize mutable inference state. Transactions at a tied offset are scored together before history updates; later requests cannot append another group at an already processed offset.
- Each request persists its scoring batch, transaction mappings, aligned prediction mappings and outbox payload in one SQL transaction. Bulk inserts preserve foreign-key order and do not commit per row. Ambiguous commit errors disable serving until restart/replay; the state journal restores history/RNG on rejected/failed requests.
- Same-key/same-payload retries return the recorded response; changed payloads conflict. Transaction identifiers and persisted model hashes are checked during recovery. Restart verifies recorded predictions before accepting traffic.
- Outbox claims use ordered `FOR UPDATE SKIP LOCKED`, bounded merged groups and one Neo4j transaction per group. UNWIND/MERGE uses unique graph keys. SQL acknowledgement follows graph commit; a lost acknowledgement replays the immutable projection without duplicates. Failed groups remain pending; retries back off, notifications are hints and polling recovers lost hints.
- Neo4j remains investigation state, separate from chronological inference history. Projection completion can lag a successful score. SQL and Neo4j are not a distributed atomic transaction; the outbox supplies eventual consistency and at-least-once delivery.

Focused tests cover rollback, merged-group failure/replay, dense association bounds, unique indexes, tied/late events, payload conflicts, lost notifications and restart recovery. Scaling multiple inference writers remains unsupported. Replay cost grows with persisted history; no long-horizon recovery capacity claim is made.

## Security residuals — OPEN

Fresh local Trivy 0.77.0 reports for API, dashboard and optional MLflow each contain **53 HIGH package findings across 21 packages, representing 16 distinct CVEs; zero CRITICAL and zero fixable HIGH**. All findings are in Debian OS packages; the reports contain no Python-package HIGH/CRITICAL findings. The repeated count reflects related binary packages, not 53 independent CVEs. Reports and policy output are retained as `closure/trivy-*.json` and `closure/scan-policy.log`.

| Affected component | Distinct CVEs | Relevant residual exposure |
| --- | ---: | --- |
| util-linux | 4 | Local mount/namespace or privilege-sensitive operations; serving does not invoke these administration paths. |
| dpkg | 1 | Archive/source processing; no package installation in request handling. |
| libacl | 1 | Path/symlink ACL operations in local privileged callers. |
| glibc | 1 | Locale conversion memory safety; a general runtime library, so absence of a direct application call does not prove unreachability. |
| ncurses | 1 | Malformed input in terminal/infocmp paths. |
| SQLite | 6 | FTS/session/corrupt-database/recovery paths. MLflow uses SQLite, so these require particular attention despite no configured FTS/session/recovery use. |
| systemd libraries | 1 | Local privilege/homed paths; no homed daemon configured in the application. |
| Perl Archive::Tar | 1 | Resource exhaustion on untrusted archives; no serving archive extraction through Perl. |

These conditions are a triage of scanner descriptions, not an exploitability assessment or proof that code is unreachable. Non-root UID 10001, dropped capabilities, `no-new-privileges`, read-only application roots, constrained tmpfs, loopback ports and private database networking reduce exposure without fixing the packages. Required transitive/runtime libraries were not manually stripped. Optional MLflow is unauthenticated on the trusted internal network; do not expose it publicly.

Before release, refresh vendor images/advisories, rescan exact candidates and obtain explicit owner disposition of unresolved HIGH risks. GitHub protected environments, reviewer requirements and opt-in variables must be configured server-side; their presence cannot be established from workflow YAML. Runtime authentication is a shared API key, not user-level authorization. HTTPS/reverse proxy, stronger identity controls and signed provenance remain future deployment gates. No remote rollout or live rollback was exercised.

## Artifact integrity and DVC

All **43/43 SHA-256 hashes** match the pre-review baseline, including the frozen bundle, checkpoints and evaluation artifacts (`closure/frozen-integrity.json`). Root `pyproject.toml`, `uv.lock`, DVC files, Alembic history and native startup scripts have no Phase 18 diff. Training dependencies are preserved; containers have their own locked runtime environment.

The existing Homebrew database still has two serving transactions/two predictions and migration `0015_backend`. The original `fraud-neo4j` remains stopped with exit code 0 and no OOM; it was not started to recount the historical graph. Its volumes were not changed. Review stacks are stopped and their named volumes retained. Git branch, HEAD and the pre-existing stash remain unchanged.

Read-only `dvc status --json` reports **15 dependency-only stale stages**, with no changed outputs. Thirteen stages carry older root `pyproject.toml`/`uv.lock` fingerprints. `e4_inference_bundle` additionally references the old bundle-loader source, and `e4_inference_verify` references loader/metric source changed to defer offline-only imports. The numerical paths remain covered, but neither hash parity nor DVC status proves full pipeline reproduction. No lock refresh, `dvc repro` or `dvc commit` was attempted. Reproduction/disposition requires an explicit later owner decision.

## Evidence and performance claims

Closure evidence is under ignored `artifacts/phase18/closure/`; benchmark evidence remains under `artifacts/phase18/serving-optimization/`. These local evidence files are preserved but will not automatically accompany a PR; the owner must retain or share reviewed synthetic reports separately.

- **82 focused tests passed with isolated live PostgreSQL/Neo4j and zero skips**, including historical import compatibility. A separate frozen E4 HTTP run passed authentication, tied scoring, exact retries, SQL/outbox/graph consistency and restart replay. Only disposable test resources were removed.
- Rebuilt ARM64 API/dashboard passed private E4 Compose startup, all five Streamlit AppTest pages, six graph modes, review workflow, persistent full-stack recreation and duplicate prevention. Host API `/health`, authenticated `/ready` and dashboard health each returned **200**. This closure run took **66.25 s** to stack readiness; its first scoring call took **56.04 ms**. These are single functional observations, not replacement benchmark statistics. No manual browser interaction was executed.
- The current scans passed the configured blocking policy while retaining all unfixed HIGH findings. **24 correction tests passed**; the final overlapping model/serving/benchmark suite passed **47 tests**, skipping one live-only graph test already passed in the isolated 82-test run. Ruff, scoped pre-commit, workflow lint, Compose configuration checks and whitespace verification are recorded alongside these logs. Starlette emits a dependency deprecation warning; no test failed.
- Previously measured matched workloads show single-request P95 **8.67 → 8.52 ms**, batch-256 SQL persistence **26.50 → 16.07 ms**, and 3 requests/s graph drain **15.65 s → 0.012 s**. Mean/P99 and 50-client burst P95 regressed; the report retains those results. No further performance optimization was performed during closure.
- The highest tested passing offered rate was **160 requests/s for 30 s**, with scheduled end-to-end P95 **97.34 ms**. **200 requests/s failed** the provisional 100 ms target through queueing, despite no infrastructure error. This is a short, narrow synthetic local workload, not a maximum sustainable production capacity guarantee.
- Archived Linux before/after predictions match exactly for the compared prefix; native/container raw scores differ by at most **2.384e-7**, calibrated probability differences remain below **1e-6**, and review decisions match. All batch sizes remain covered. See [serving evidence](phase_18_serving_optimization.md) for sample sizes, image provenance, CPU/memory and concurrency results.

Benchmark scripts retain reproducible seeds, warm-up, repeated batch/concurrency samples, scheduled-arrival latency, temporal rejection classification, stage timings and resource sampling. Original HTTP benchmark clients ran inside Docker after host connection failures; the closure networking correction does not retroactively establish host-browser latency. Fixed run order, uncontrolled thermal/cache state, short duration, small tail samples, low-cardinality inputs and no AMD64/TLS/WAN load measurement remain limitations.

## Repeat verification and owner gates

Run from the repository root with locked dependencies already installed. Never point integration fixtures at existing application databases: they truncate tables. Set `FRAUD_TEST_DATABASE_URL` to a newly created disposable PostgreSQL database and `FRAUD_TEST_NEO4J_URI`/`FRAUD_NEO4J_PASSWORD` to a separate empty test Neo4j server, with credentials loaded privately. The native/imported graph is not a test target.

```bash
OMP_NUM_THREADS=1 uv run --no-sync pytest -q -rs \
  tests/test_backend.py tests/test_backend_neo4j.py \
  tests/test_dashboard_backend.py tests/test_historical_import.py \
  tests/test_dashboard.py tests/test_local_startup.py \
  tests/test_containers.py tests/test_serving_optimization.py \
  tests/test_benchmark.py tests/test_phase18_closure.py
OMP_NUM_THREADS=1 uv run --no-sync pytest -q \
  tests/test_phase14_inference.py tests/test_serving_optimization.py \
  tests/test_benchmark.py tests/test_containers.py tests/test_phase18_closure.py
python3 scripts/verify_containers.py --private --project fraud-closure-repeat \
  --output artifacts/phase18/closure-repeat.json
python3 scripts/check_image_scan.py artifacts/phase18/closure/trivy-{api,dashboard,mlflow}.json
docker compose --env-file .env.compose.example config --quiet
docker compose --env-file .env.compose.example -f compose.yaml -f compose.private.yaml config --quiet
docker compose --env-file .env.compose.example --profile mlflow config --quiet
FRAUD_EXTERNAL_DATABASE_USER=synthetic docker compose --env-file .env.compose.example \
  -f compose.yaml -f compose.private.yaml -f compose.external.yaml config --quiet
```

The verifier requires the private authorized bundle and prebuilt images. It creates its own project volumes, stops only that project's containers and retains those volumes. For benchmark repetition use the existing [matched-workload commands](phase_18_serving_optimization.md#repeat-commands), not ad hoc performance claims. Startup/shutdown commands remain in [container operations](phase_18_containers.md).

Before merge, the owner must run all repository-wide checks listed in [AGENTS.md](../AGENTS.md), inspect untracked Phase 18 files and hook edits, review stale DVC dependencies, and observe hosted CI on both architectures. Before publishing/deployment, resolve the separate security and protected-environment gates above. Those actions are pending; no later roadmap phase was started.

## Files changed by closure review

`compose.yaml`; `.github/workflows/ci.yml`; `docker/entrypoint.py`; `scripts/configure_compose.py`, `check_image_scan.py`, `publish_images.py`, `deploy_compose.py`; `tests/test_containers.py`, `test_phase18_closure.py`; `docs/phase_18_containers.md`, `phase_18_benchmarking.md`, `phase_18_closure.md`, `technical_decision.md`.

The broader uncommitted Phase 18 implementation also includes the three Dockerfiles, runtime lock/constraints, context allowlist, Compose overrides/environment template, deploy workflow, backend synthetic/outbox/bulk-persistence changes, dashboard mode presentation, lazy offline imports, benchmark/report/comparison scripts, verification tooling, tests and README/architecture/operations documentation. Existing earlier edits remain preserved; nothing was staged.
