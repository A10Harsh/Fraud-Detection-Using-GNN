# Phase 15A–15E — Experimental E4 backend

## Scope and architecture

The FastAPI service loads the verified [Phase 14 bundle](phase_14_mlops_inference.md) once in its lifespan. It reuses the standalone E4 discriminator, frozen ten-feature transforms, training vocabularies, strict-prior sampler, Platt calibration and threshold **0.22193047404289246**. Every response and model record retains experimental portfolio status. Production promotion, held-out operating-constraint acceptance and all 15 model risks remain OPEN.

PostgreSQL is authoritative for the operational event stream after the immutable bundle's training/validation history boundary. Each accepted request atomically stores its ordered transactions, predictions, model reference, response and graph outbox entry. Neo4j is a recoverable investigation projection. It is never queried for model computation. No raw split import, held-out access, retraining or recalibration is performed.

```mermaid
flowchart LR
  A[Authenticated complete timestamp groups] --> B[FastAPI schemas and request bounds]
  B --> C[Single ordered inference writer]
  F[Frozen Phase 14 bundle] --> C
  C --> D[(PostgreSQL events, predictions, outbox)]
  D --> E[Retrying idempotent projector]
  E --> G[(Neo4j shared attributes)]
  D --> H[Restart replay and prediction check]
  H --> C
```

## Temporal and recovery contract

- Submit rows in chronological raw `TransactionDT` order. All rows at one offset must be in the same request with `timestamps_complete: true`. Single scoring asserts that its timestamp group has one transaction. A later request at or before the last committed offset is rejected with HTTP 409; the service does not silently reorder, buffer or backfill late arrivals.
- Pydantic requires every raw source column, with explicit nulls for unavailable associations. Unknown fields, labels, nonfinite numbers, fractional offsets and incomplete-timestamp declarations are rejected. Missing and unseen values stay distinct and create no shared inference node.
- A PostgreSQL session advisory lease admits one API writer per database, and an in-process lock serializes predictions. Multiple Uvicorn workers fail startup rather than maintain divergent histories. Concurrent distinct requests at the same offset cannot exchange information: one may commit and the other receives 409. Producers must group tied rows before submission.
- `Idempotency-Key` identifies the complete ordered request body. An exact retry returns the stored response without advancing history/RNG. Reusing the key with another body or resubmitting a transaction under a new key returns 409. Idempotency is persistent, including across restarts.
- A request journal records only affected history lengths and RNG state. Input failures restore the entire request, including earlier offset groups. Database/commit failures restore memory and block further scoring until restart because a lost commit acknowledgment may be ambiguous. Restart replays committed batches in original group/order and checks every recorded prediction within `1e-6` before readiness.
- The authoritative writer connection also owns the lease: loss of that connection aborts its writes. This is a single-process portfolio design; distributed writers and automatic failover are deferred.
- Neo4j outage does not discard a committed prediction. The worker retries the durable outbox. `MERGE` and uniqueness constraints tolerate a crash after graph commit but before SQL acknowledgment. Graph queries may lag and report a projection rather than the inference graph. After graph storage loss, explicitly requeue all SQL outbox rows to rebuild the projection.

## PostgreSQL schema

Alembic revision `0015_backend` creates five tables with foreign keys and UTC receipt/prediction timestamps:

| Table | Keys and purpose |
|---|---|
| `serving_model_versions` | Bundle SHA-256 primary key, unique version, frozen threshold/configuration and serving availability declaration |
| `scoring_batches` | Sequence primary key, unique idempotency key, request hash, model reference and exact response |
| `serving_transactions` | Unique transaction ID, raw `transaction_dt`, batch/position, raw submitted fields, receipt time |
| `serving_predictions` | One prediction per transaction, model FK, raw logit, calibrated probability, review recommendation and timestamp |
| `graph_outbox` | One projection per committed batch, attempt count and synchronization timestamp |

Checks enforce nonnegative offsets/positions and probabilities/thresholds in range. Indexes cover `(transaction_dt, transaction_id)`, `(review_recommended, transaction_id)` and pending graph deliveries. History/alert endpoints use bounded transaction-ID keyset pagination; they expose only operational records accepted by this API. No labels or immutable training/validation transactions are copied into these operational tables.

## Neo4j contract

There are 15 constrained node labels: `txn` and the 14 Phase 6 entity types. Fourteen `has_<entity_type>` relationships are stored once from transactions to attributes; reverse traversal uses the same relationship. No synthetic reverse duplicate or additional model relation is introduced. Entity keys hash the typed exact source value; missing values are skipped and distinct unseen values are not pooled. Hashes are identifiers, not a privacy guarantee or evidence of verified identity/fraud rings.

Cypher values are parameters; labels and relation names come only from the existing `ENTITIES` allowlist. Writes occur in managed Neo4j transactions. Neighborhood retrieval returns at most 14 first-hop attributes and up to the requested 1–100 strictly earlier transactions per attribute, under a query timeout. Tied/future transactions are excluded. These display bounds do not modify topology or the model sampler. The projection includes only API-ingested records, not the bundle's complete baseline history.

## API contracts and safety

| Method/path | Purpose |
|---|---|
| `GET /health` | Public liveness; no artifact/transaction details |
| `GET /ready` | Model/SQL readiness and pending projection count |
| `GET /model` | Version, bundle hash, exact threshold, feature order, history offset and experimental restriction |
| `POST /predictions` | One transaction plus `timestamps_complete: true` |
| `POST /predictions/batch` | 1–256 ordered transactions plus `timestamps_complete: true` |
| `GET /transactions?after=-1&limit=25` | Operational prediction history |
| `GET /alerts?after=-1&limit=25` | Frozen-threshold review recommendations, not confirmed fraud |
| `GET /graph/neighborhood/{id}?limit=25` | Bounded typed shared-attribute neighborhood |
| `GET /analytics` | Counts, mean predicted probability and pending graph batches |

All routes except liveness require `X-API-Key`. Prediction routes also require `Idempotency-Key`. Bodies are bounded to 1 MiB even for streamed requests; pagination is at most 100 records. Validation errors return field paths/types without echoing source values. Structured logs contain generated request IDs, method, status and latency, excluding bodies, API keys and query paths. OpenAPI/docs endpoints are disabled. HTTP 401 means invalid key, 413 request limit, 422 contract violation, 409 ordering/idempotency conflict and 503 unavailable service. `/ready` reports core readiness even while asynchronous graph delivery is pending.

`configs/api/feature_availability.yaml` matches all raw sources and exact frozen feature ordering. Its evidence is explicitly **synthetic producer contract only**. It does not establish prediction-time availability of IEEE-CIS fields in a real institution or approve production use.

## Minimal macOS setup and usage

Use an existing local PostgreSQL service (verified with PostgreSQL 19) and a standalone Neo4j 5.26+ service. Complete Docker Compose and deployment automation remain Phase 18 work. The following commands use local socket PostgreSQL authentication and generate credentials in the current shell:

```bash
uv sync --locked --group backend
createdb fraud_portfolio
export FRAUD_DATABASE_URL='postgresql+psycopg:///fraud_portfolio'
export FRAUD_API_KEY="$(uv run --no-sync python -c 'import secrets; print(secrets.token_urlsafe(32))')"
export FRAUD_NEO4J_PASSWORD="$(uv run --no-sync python -c 'import secrets; print(secrets.token_urlsafe(32))')"
export FRAUD_NEO4J_URI='bolt://127.0.0.1:7687'
export FRAUD_NEO4J_USER='neo4j'
export FRAUD_NEO4J_DATABASE='neo4j'
export FRAUD_MODEL_BUNDLE='artifacts/phase14/e4_inference_bundle.zip'
export FRAUD_MODEL_VERSION='E4_Experimental_Candidate/2'
export NEO4J_AUTH="neo4j/$FRAUD_NEO4J_PASSWORD"
docker run -d --name fraud-neo4j -p 127.0.0.1:7474:7474 -p 127.0.0.1:7687:7687 \
  -e NEO4J_AUTH -v fraud-neo4j-data:/data neo4j:5.26-community
uv run --no-sync alembic -c alembic_backend.ini upgrade head
OMP_NUM_THREADS=1 uv run --no-sync uvicorn fraud_detection.backend.app:create_app \
  --factory --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
```

Retain credentials in an approved secret store for later shells/restarts; a new API key immediately invalidates previous clients. Reusing the Neo4j data volume requires its existing database password. Keep the bundle private and available at startup. Run the following in another terminal with the same API-key environment:

```bash
curl -s http://127.0.0.1:8000/health
curl -s -H "X-API-Key: $FRAUD_API_KEY" http://127.0.0.1:8000/model
uv run --no-sync python -m fraud_detection.backend.demo seed --batch-size 8
curl -s -H "X-API-Key: $FRAUD_API_KEY" 'http://127.0.0.1:8000/transactions?limit=5'
curl -s -H "X-API-Key: $FRAUD_API_KEY" http://127.0.0.1:8000/analytics
```

The seed command creates only synthetic rows with explicit nullable fields and a new complete timestamp group. Use another `--start-id` for another seed run; intentional exact retries must repeat the original body and idempotency key. Do not attach held-out or restricted data to this API. `Ctrl-C` stops the service gracefully. Start the same command against the same bundle/database to recover; replay failures block startup rather than silently changing predictions. After restoring an empty Neo4j database, run `uv run --no-sync python -m fraud_detection.backend.demo requeue-graph` and let the background worker replay SQL outbox entries.

## Verification and observed limits

Focused checks cover schemas, request bounds/authentication, idempotency, tied/future exclusion, namespace isolation, concurrent writes, rollback, lost commit acknowledgments, corrupted replay evidence, outbox retry, migration parity and restart recovery. The data-free run passed **19 tests**, with three live-service gates skipped; the separate live PostgreSQL/Neo4j run passed **all 15 tests with no skips**, including SQL-to-graph redelivery after a lost acknowledgment. SQLite is used only for unit fixtures. Live tests used PostgreSQL 19 and a temporary `neo4j:5.26-community` container (image digest `sha256:1d8d184679210c332c1ce719bc6b4d17dbed03ee80c419d0c10296fe6ecf3fd5`); its generated credentials and container were removed afterward. Scoped Ruff, formatting, pre-commit, YAML, Markdown-length, lock-consistency and Git whitespace checks passed. The subsequent repository-wide verification passed 333 tests, with three live-service tests skipped because their URLs were not configured, plus Ruff, formatting, all-files pre-commit and both Git whitespace checks. The Phase 14 notebook was corrected for annotations/strict zip and executed again; the legacy XGBoost stage-order assertion now permits appended E4 stages while preserving benchmark order, lineage and data-access checks. Hosted CI remains pending. Verification commands:

```bash
OMP_NUM_THREADS=1 uv run --no-sync pytest -q tests/test_backend.py tests/test_backend_neo4j.py tests/test_phase14_inference.py
createdb fraud_phase15_test
FRAUD_TEST_DATABASE_URL='postgresql+psycopg:///fraud_phase15_test' \
  FRAUD_TEST_NEO4J_URI="$FRAUD_NEO4J_URI" OMP_NUM_THREADS=1 \
  uv run --no-sync pytest -q tests/test_backend.py tests/test_backend_neo4j.py
```

For a bounded benchmark, stop any API using the benchmark database, migrate a **separate disposable PostgreSQL database**, and set `FRAUD_DATABASE_URL` to it before running `OMP_NUM_THREADS=1 uv run --no-sync python -m fraud_detection.backend.demo benchmark --requests 20 --batch-size 8`. It starts loopback Uvicorn, records one warm-up plus 20 measured requests, then shuts down. Results are written outside Git to `artifacts/phase15/benchmark.json`.

Measured locally with real frozen E4 and PostgreSQL, synthetic batches of eight, and asynchronous Neo4j unavailable: startup **0.954 s**, mean latency **7.18 ms**, median **6.94 ms**, p95 **9.05 ms**, throughput **1,115 transactions/s**, peak process RSS **805 MiB**. HTTP parsing, authentication, preprocessing, sampling, inference and SQL commits are included; graph projection is asynchronous and excluded from response latency. Replaying all **168** committed synthetic transactions at restart verified every prediction in **0.836 s**. These are bounded single-client measurements, not load/capacity or production latency guarantees.

The lockfile retains every previously locked package version and adds only six missing backend driver/client packages. The existing CPU-only CI installs the backend group so synthetic API tests can run; live databases remain opt-in, with no new CI service/deployment automation. Hosted CI has not run in this session. The installed Starlette emits a deprecation warning for its supported `httpx` test client; tests still pass. PostgreSQL migrations matched SQLAlchemy metadata. DVC reports expected `pyproject.toml`/`uv.lock` dependency changes in existing stages; the frozen bundle, outputs and DVC lockfile were preserved rather than recomputed for this backend phase. Feature availability approval, TLS/reverse proxy, rate limiting, key rotation policy, row-level authorization, production durability/backups, large-history replay performance and distributed serving remain unresolved. A different bundle/version requires a separately controlled operational stream; this service refuses to replay a mixed-model history. All 15 model risks remain open.

Implementation follows the existing [FastAPI lifespan](https://fastapi.tiangolo.com/advanced/events/) and [Neo4j managed transaction](https://neo4j.com/docs/python-manual/current/transactions/) interfaces. PostgreSQL session advisory locks provide the single-writer lease; see [PostgreSQL lock documentation](https://www.postgresql.org/docs/current/explicit-locking.html#ADVISORY-LOCKS).
