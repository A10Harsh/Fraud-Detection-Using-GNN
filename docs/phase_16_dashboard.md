# Phase 16A–16F — Fraud intelligence dashboard

## Scope and status

Five Streamlit pages use authenticated FastAPI requests exclusively. The dashboard never opens PostgreSQL, Neo4j, prediction Parquet files or model weights. The backend retains the frozen Phase 14 E4 model, Platt calibrator and **0.22193047404289246** threshold. E4 remains experimental and unapproved for financial decisioning; all 15 model risks remain open. Phases 10–13 and 17 remain deferred. Container/delivery configuration is now documented in [Phase 18](phase_18_containers.md); production approval and remote deployment remain pending.

| Page | Implemented behavior |
|---|---|
| Overview | Scored operational transaction/amount totals, review counts/amounts/rate, mean probability, raw-offset trends, probability histogram, recent flagged rows and backend readiness |
| Fraud Prediction | Schema-driven single form, synthetic CSV example, bounded CSV validation/scoring, persistent idempotency keys, clear HTTP 409 feedback and downloadable results |
| Transactions | ID lookup, amount/probability/review/raw-offset filters, server pagination/sorting, source details, version, synchronization status and graph navigation |
| Review Queue | Dedicated view of actual review recommendations with the same server filters and details |
| Graph Explorer | Six bounded graph modes, PyVis zoom/pan/drag/selection, typed colors/shapes, relationship labels, legends, node details and expansion seeds |

The Model Performance page was removed at the owner’s request. The authenticated performance endpoint and frozen evaluation evidence remain available to backend consumers.

**Browser follow-up (2026-12-29):** the [actual E4 gallery](application_gallery.md) covers all five pages and six modes with invented operational records. It also discloses an existing renderer defect: PyVis 0.3.2 drops supplied colors when `group` is set. The displayed color legend is unreliable; use recorded review flags, typed shapes and relationship labels. No application code was changed for the portfolio. Historical AppTest timings below remain distinct from these browser checks.

The dark theme is configured in `.streamlit/config.toml`. HTTPX clients are reused by Streamlit resources; state retains inputs/results/graph selections without loading another model. Loading and validation/service errors are displayed explicitly. All outputs distinguish review recommendations from confirmed fraud. Amounts use dataset units and are never described as prevented losses.

## API extensions and data boundaries

The existing Phase 15 API remains compatible. New authenticated endpoints are:

| Endpoint | Purpose |
|---|---|
| `GET /dashboard/contract` | Actual serving JSON schema, synthetic example, bounds, history offset and frozen threshold |
| `POST /dashboard/validate` | Pydantic validation without inference/history mutation |
| `GET /dashboard/overview` | SQL aggregates over scored operational records only |
| `GET /dashboard/transactions` | Filtered/paginated/sorted records, payload details and graph synchronization status |
| `GET /dashboard/graph/statistics` | Persisted typed node/relationship counts and raw-offset range |
| `POST /dashboard/graph` | Bounded typed structural views using validated filters |
| `GET /dashboard/performance` | Verified aggregate evaluation evidence; no raw prediction rows |

There is no new SQL schema: aggregates and filters reuse Phase 15 tables. Transaction queries bind values and use an allowlist for sorting. Page size is at most 100; CSV prediction requests remain bounded to 256 rows/1 MiB. CSV columns must exactly match the serving contract and exclude labels. Inputs preserve strict chronological ordering and complete tied groups. The UI does not split oversized groups or silently reorder late rows; the backend returns HTTP 409 when appropriate. Exact retries reuse a content-derived idempotency key and the stored response.

Neo4j outbox projection now includes actual calibrated probability, review recommendation and model version. Old outbox payloads are enriched from their recorded SQL responses, never by rerunning inference. For a pre-Phase-16 graph, run `python -m fraud_detection.backend.demo requeue-graph` once under the backend environment to refresh these properties. Pending synchronization remains visible in transaction details/readiness.

Performance data comes from checksummed `models/phase9a/full_validation/*_validation.parquet`, `models/phase9bc/evaluation/summary.json`, the pinned frozen E4 configuration and recorded `models/phase9d/heldout/evaluation/metrics.json`. Curves use the verified final chronological validation comparison subset (29,527 rows) and its already selected calibrators. Source hashes and period alignment are checked. Held-out labels/predictions are not reopened. Missing evidence is explicitly unavailable. Aggregate curves are bounded to 200 points. Backend evaluation summaries are cached until restart; installing different evidence requires restarting the backend. Live counts, validation results and held-out results remain separate populations.

## Graph modes and display bounds

| Mode | Semantics |
|---|---|
| Global Graph | Typed population totals plus a bounded structural sample; never the complete network |
| Transaction Graph | Selected transaction with one-hop entities or two-hop shared transactions |
| Fraud Network | Actually scored transactions flagged by E4, with their observed shared attributes; isolated recommendations remain valid |
| Entity Graph | Typed opaque entity key or Phase 6 training-node index, total persisted degree and bounded one-/two-hop associations |
| Community Graph | Connected groups of the bounded selected view, not a full-network community partition or fraud-ring claim |
| Temporal Graph | A bounded view filtered using raw `TransactionDT` offsets, without invented calendar dates |

All modes accept entity-type, probability, raw-offset, hop and neighborhood filters. Rendering is independently limited to **500 nodes/1,500 edges**; per-entity expansion is at most 50 transactions. Seed selection is capped at 30, with lower caps from the chosen node limit. These are investigation/display bounds and do not alter graph topology or the frozen inference sampler. Structural samples are not population estimates. Unscored nodes remain gray; only recorded E4 review flags color transactions red/green. Entity degree describes all persisted associations, while displayed neighbors may be filtered/capped.

PyVis labels/tooltips are escaped; selection details use text rather than injected HTML. Node identifiers/details are available for expanding another bounded view. The graph uses native reverse traversal of 14 stored `has_<entity>` relations, equivalent to the model's 28 directed relations. There are exactly 15 node namespaces. Known typed training indices are separate from the standalone E4 embedding index namespace and are never used for model computation. Community grouping uses a small bounded adjacency traversal; the existing Phase 6 full-graph CSR summary is not rerun for an interactive page.

## Historical training graph initialization

No active/configured Neo4j population was available at implementation start. The source graph artifacts were present and their label-free mapping/vocabulary/forward-array checksums were verified. They contain **413,378 transaction nodes, 15,196 typed entity nodes and 4,019,931 logical relationships**. No labels or raw split tables are needed by the importer.

`backend.historical_import` reads the existing manifests, transaction mapping, normalized typed vocabularies and memory-mapped forward arrays. It verifies provenance, shapes, index bounds, sorted/unique associations and source counts. Typed tokens map into the existing Phase 15 graph-key namespace without modifying source artifacts. Batched parameterized `MERGE` writes and uniqueness constraints preserve entities and relationships. Transaction ID/offset and existing typed-index conflicts stop the import. Historical transactions remain unscored; no training predictions are fabricated.

An atomic JSON checkpoint records source/target/limit identity and completed batches. A crash before checkpoint update repeats a safe `MERGE` batch. Verification counts the selected source scope, so a bounded import can precede the full import without duplicating topology. Resume requires the same source, target and limit. Use one historical source per Neo4j target; synthetic and private datasets should use separate targets. If graph storage is lost, `--restart` replays the import from its immutable artifacts. Operational graph projection and historical import are separate from the inference engine's in-memory/SQL replay state.

During initial implementation, only a **100-transaction sample** was imported from actual training artifacts: **225 typed entities and 944 relationships**. Counts matched, resumption preserved them and duplicate prevention was verified. The complete multi-million-edge import was **not executed during that initial run**; run it manually after reviewing resources and selecting a private target:

Set `FRAUD_NEO4J_PASSWORD` in the same terminal as the import command, using the **existing database password**, not a newly generated value. The importer securely prompts when the variable is absent in an interactive terminal; noninteractive execution fails before artifact scanning or database connection with configuration instructions. A `.env` file is not automatically loaded. Optional `FRAUD_NEO4J_URI`, `FRAUD_NEO4J_USER` and `FRAUD_NEO4J_DATABASE` default to `bolt://127.0.0.1:7687`, `neo4j` and `neo4j`.

```bash
# Same Neo4j environment as the backend; run from the repository root.
uv run --no-sync python -m fraud_detection.backend.historical_import \
  --limit 100 --checkpoint artifacts/phase16/bounded_import.json

# Full private training graph: explicit authorization, resumable checkpoint.
uv run --no-sync python -m fraud_detection.backend.historical_import \
  --execute-full-import --batch-size 1000 \
  --checkpoint artifacts/phase16/full_import.json

# Public/synthetic alternative: a separate Neo4j target, no dataset artifacts needed.
uv run --no-sync python -m fraud_detection.backend.historical_import \
  --synthetic --checkpoint artifacts/phase16/synthetic_import.json
```

The synthetic alternative creates six invented transactions, 14 typed entities and 84 logical relationships with no labels/predictions. Do not connect a public demonstration to the private training graph, operational private records, or row-level evaluation artifacts. Counts remain “persisted network” counts until manual full-import verification completes; a partially initialized graph is not presented as the complete source graph.

## Startup

Use the [local application guide](local_application.md) for private `.env` configuration, one-command startup/shutdown, logs and failure recovery. The scripts use the existing PostgreSQL database and `fraud-neo4j` container without repeating the historical import. The guide records current full-graph connectivity and live dashboard verification separately from the original bounded measurements below. Full deployment authentication/TLS, monitoring and CI/CD remain outside this phase.

## Verification and measured limits

Focused tests cover API authentication/idempotency/errors, CSV contracts/limits, safe HTML, node bounds, components, SQL filtering/pagination/amounts, read-only validation, source checksum tampering, namespace mapping, live import/resumption/duplicates and six graph modes. The original six pages were executed with Streamlit AppTest against the live frozen E4 backend, PostgreSQL and a temporary Neo4j service using synthetic operational rows. Temporary services/credentials were removed after verification. Generated checkpoints/results remain under ignored `artifacts/phase16/`.

The full regression suite passed **350 tests**, with four optional live-service gates skipped in that data-free run. The latest focused run passed **36 tests** with three live gates skipped; the separate live PostgreSQL/Neo4j run passed **8 tests without skips**, including typed-index lookup, one-hop bounds, private-property filtering and full/bounded import resumption. Ruff, formatting, all-files/scoped pre-commit, lock compatibility, Markdown-length and Git whitespace checks passed. Hosted CI has not run in this session.

| Bounded measurement | Observed local result |
|---|---|
| Import 100 training transactions / 225 entities / 944 relationships | 0.974 s after source verification |
| Resume completed sample, unchanged counts | 0.028 s |
| Live overview endpoint | 25.4 ms |
| Verified performance endpoint, cold cache | 89.7 ms |
| Graph modes: global / transaction / fraud / entity / community / temporal | 63.5 / 93.2 / 27.3 / 53.5 / 9.4 / 12.6 ms |
| AppTest page execution: overview / graph / prediction / transactions / review / performance | 0.404 / 0.819 / 0.177 / 0.172 / 0.184 / 0.238 s |
| Combined E4/API/AppTest verification-process peak RSS | 976.6 MiB |

Graph query measurements used at most 100 nodes, 150 edges and five neighbors per entity. They are individual bounded observations, not p95/capacity estimates. The live synthetic run contained 24 scored rows and 12 actual E4 recommendations; these happened to have no entity associations, so Fraud Network correctly displayed isolated recommendation nodes rather than fabricating shared links. The separately launched Streamlit server passed its HTTP health check. The browser automation host was unavailable, so browser-level visual/canvas interaction verification remains manual.

The live run used a 100-transaction training graph sample plus 24 synthetic scored rows. It measured bounded graph-query and dashboard loading latency, not full-graph capacity. Browser rendering/physics and concurrent-user performance are not covered by AppTest timings. Full-network import duration and graph-query latency on four million relationships remain pending manual measurement. All model risks, held-out operating-constraint failures and production restrictions remain unchanged.

```bash
OMP_NUM_THREADS=1 uv run --no-sync pytest -q tests/test_dashboard.py \
  tests/test_dashboard_backend.py tests/test_historical_import.py tests/test_backend.py
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync pre-commit run --all-files
```

Optional live gates require `FRAUD_TEST_DATABASE_URL` (a dedicated PostgreSQL test database), `FRAUD_TEST_NEO4J_URI` and `FRAUD_NEO4J_PASSWORD`. Test fixtures isolate SQL schemas; Neo4j requires a fresh disposable service/container, never the application graph. See [isolated verification](local_verification.md) for exact requirements, commands and current review results. All previously locked dependency versions were preserved. Adding the dashboard group invalidates broad DVC dependency fingerprints; existing model/feature artifacts and `dvc.lock` were preserved instead of reproducing upstream or held-out stages.

The implementation follows [Streamlit navigation/testing](https://docs.streamlit.io/develop/concepts/multipage-apps/page-and-navigation), [PyVis HTML generation](https://pyvis.readthedocs.io/en/stable/_modules/pyvis/network.html), and [Neo4j bounded subqueries](https://neo4j.com/docs/cypher-manual/current/subqueries/call-subquery/). No new model family, calibration, threshold or promotion decision was introduced.
