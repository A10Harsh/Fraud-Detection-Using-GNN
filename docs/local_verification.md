# Historical pre-Phase-18 review and isolated verification

At this historical review, the application was Phase 16 dashboard integration plus local startup support. Phase 18 had not been implemented (see the later [Phase 18 implementation](phase_18_containers.md)): there are no project Dockerfiles, Compose configuration, application images, deployment workflows or container security/deployment gates. `.github/workflows/ci.yml` is CPU regression CI, extended with the dashboard dependency group. It does not establish container or deployment readiness.

At that earlier review, `docker compose config --quiet` reported `no configuration file provided: not found`. That was an absent future-phase deliverable, not a malformed Compose file; current configuration and validation are covered by Phase 18. Use [local startup](local_application.md) for the current application. Do not add deployment infrastructure merely to make this command pass.

## Dependency and DVC review

The dashboard group adds Streamlit, Plotly, PyVis, HTTPX and Pydantic. Compared with HEAD, `uv.lock` adds 10 packages: altair, itsdangerous, jsonpickle, plotly, pyarrow, pydeck, pyvis, streamlit, watchdog and websockets. No existing locked package record changed except the project's own dependency metadata; no existing version changed or package was removed.

Observed DVC status: 14 stages have changed dependency fingerprints only. Thirteen depend on both `pyproject.toml` and `uv.lock`; `e4_inference_bundle` depends on the changed `uv.lock`. No changed outputs were reported. The global dependency files include dashboard-only additions, so their byte changes invalidate upstream fingerprints even though existing training/inference package versions are unchanged.

This does not prove reproduction under the new environment. Preserve `dvc.lock`, frozen bundles and checkpoints; document the known stale dependency fingerprints. Do not use `dvc commit` to represent an unperformed run or run `dvc repro` across training/held-out stages. Narrower environment fingerprints would need a separately reviewed provenance change. Packaging changes do not approve model promotion or close model risks.

## Four optional live integration gates

- `tests/test_backend.py::test_postgres_single_writer_lease_and_migration`
- `tests/test_backend.py::test_committed_outbox_projects_idempotently_to_live_neo4j`
- `tests/test_backend_neo4j.py::test_live_neo4j_idempotency_and_strict_prior_neighborhood`
- `tests/test_historical_import.py::test_live_import_resumption_duplicates_and_six_modes`

Provide a **dedicated PostgreSQL test database** using `FRAUD_TEST_DATABASE_URL=postgresql+psycopg:///YOUR_DISPOSABLE_TEST_DB`. The current user needs connection, schema/table creation and schema deletion privileges. The fixture migrates a UUID schema, sets its search path, acquires the writer lease and drops that schema after the test. Run serially; the writer lease is database-wide.

Provide a **fresh disposable Neo4j service/container**, with `FRAUD_TEST_NEO4J_URI` pointing at its separate loopback Bolt port. Use the `neo4j` user/database: some tests hardcode them. `FRAUD_NEO4J_PASSWORD` must contain this test service's password. Never reuse `fraud-neo4j`, its data volume, or its application URI/password. The tests write/delete graph records, create constraints and use fixed training indices; the importer test leaves synthetic nodes. A separate container is the isolation boundary for the local Community service.

After provisioning the disposable services, supply their credentials privately. With `FRAUD_TEST_NEO4J_PASSWORD` already set in your shell, use this command-scoped override; do not enable shell tracing:

```bash
FRAUD_TEST_DATABASE_URL='postgresql+psycopg:///YOUR_DISPOSABLE_TEST_DB' \
FRAUD_TEST_NEO4J_URI='bolt://127.0.0.1:17687' \
FRAUD_NEO4J_USER=neo4j FRAUD_NEO4J_DATABASE=neo4j \
FRAUD_NEO4J_PASSWORD="$FRAUD_TEST_NEO4J_PASSWORD" OMP_NUM_THREADS=1 \
uv run --no-sync pytest -q -rs tests/test_backend.py tests/test_backend_neo4j.py \
  tests/test_dashboard_backend.py tests/test_historical_import.py \
  tests/test_dashboard.py tests/test_local_startup.py
```

Remove only services/databases created for the verification after completion. Do not run historical training import or raw held-out access for this test suite. The importer gate uses invented synthetic graph fixtures only.

## Observed review — 2026-12-28

A fresh `neo4j:5.26-community` container from the already cached image and a uniquely named PostgreSQL database were created for review. Bolt startup succeeded. The focused command above, using `.venv/bin/python -m pytest` in the existing environment, passed **42 tests without skips**. The existing Starlette TestClient deprecation warning remained nonblocking.

A real frozen E4 loopback HTTP check against those disposable services passed authentication rejection, a two-row complete tied batch, exact retry, SQL history/overview, outbox synchronization, bounded graph exploration and restart replay/idempotency. No historical graph import, training or recalibration ran. The review container/database were removed; existing application services were retained. SHA-256 checks for the frozen bundle and 42 checkpoints matched before/after; existing SQL counts and graph statistics were unchanged. Temporary verification scripts, hashes and logs are ignored under `artifacts/local/`.

The owner's reported full run was **359 passed / 4 skipped**, with Ruff and pre-commit passing; these are supplied results, not a full-suite rerun by this review. Hosted CI has not been observed. Application-container build/startup and Compose E2E checks were inapplicable at that earlier review; consult Phase 18 for the later executed evidence. Browser canvas/visual verification remains manual.
