# Phase 18 — Targeted runtime dependency optimization

This increment changes only container dependency selection and offline import timing. It does not change model arithmetic, calibration parameters, training dependencies, artifact bytes, database schemas or native startup scripts. The dashboard retains five pages.

## Dependency decisions

| Dependency | Serving decision | Evidence from source and installed metadata |
|---|---|---|
| CPU PyTorch, NumPy | Retain in API | E4 tensor inference, array preprocessing, history, frozen calibration |
| Polars + runtime | Remove from API group | Used by offline bundle creation, historical import and restricted performance curves; bundle loading and online preprocessing use NumPy/Python |
| Scikit-learn | Remove from API group | Used for calibration fitting and offline metrics/curves; frozen Platt/isotonic application uses NumPy, without refitting |
| SciPy | Resolver removes from API | Required by Scikit-learn, not E4 scoring or backend SQL/graph operations |
| Joblib, Threadpoolctl, Cloudpickle, Narwhals | Resolver removes from API | No remaining API requirement; dashboard still requires Narwhals |
| SymPy, NetworkX, Jinja2, Fsspec, Setuptools | Retain | Declared PyTorch dependencies; no manual transitive dependency removal |
| Pandas, PyArrow, IPython | Retain in dashboard | Streamlit requires Pandas/PyArrow; PyVis requires IPython |
| SciPy, Scikit-learn and other vendor dependencies | Retain in optional MLflow | MLflow 3.18.1 explicitly requires them; replacing the vendor distribution is outside this targeted optimization |

API dependencies decrease from 43 to 35 installed distributions; dashboard remains 61, optional MLflow 91. The combined serving lock decreases from 84 to 77 distributions. The full `Requires-Dist` inventories are recorded under ignored `artifacts/phase18/optimization/`; extras in metadata are not necessarily installed.

Only the `api` group in `docker/runtime/pyproject.toml` loses direct requirements. uv resolves the transitive removals in `docker/runtime/uv.lock`; pinned versions of retained packages are unchanged. Root dependency groups and lock remain untouched. Compatible wheel entries are checked for Linux ARM64 and AMD64; execution measurements are ARM64 only.

`phase14_bundle._read_source`, calibration fitting/metrics and offline performance curves import their optional packages only when used. The backend's performance endpoint reports unavailable when offline evidence dependencies are absent. Restricted performance artifacts were never included in the serving image; the five retained pages do not depend on this endpoint. Native offline reporting continues with its full environment.

Historical graph import remains an explicit **native administration operation** with the existing ingestion/backend groups. It was already unsupported inside the serving image, which excludes the splitting/ingestion pipeline. Its Polars dependency and implementation remain unchanged. Verification uses invented historical rows and isolated Neo4j, never repeats the existing private historical import.

## Cache and development-file policy

The multi-stage images already exclude uv's cache, wheel downloads and training artifacts. API's builder now sets `PYTHONDONTWRITEBYTECODE=1` so its Torch CPU assertion does not generate approximately 19 MB of bytecode copied into the runtime. The resulting venv has zero `.pyc` bytes. Dashboard already had zero venv bytecode.

Do not strip required Torch/NumPy shared libraries, package metadata, license files, headers or vendored package trees. Their small potential savings do not justify breaking JIT/extensions, diagnostics or dependency validation. MLflow's vendor layers are retained; deleting files in a later layer would not recover inherited image content. No Docker prune or removal of prior images/volumes is performed.

## Reproduction

```bash
# Rebuild using existing verified ARM64 wheel cache:
docker compose --env-file .env.compose.example build --build-arg UV_OFFLINE=true api dashboard
# Fresh project names prevent mixing model streams or overwriting native data:
.venv/bin/python scripts/verify_containers.py --private --project fraud-opt-private-check \
  --output artifacts/phase18/optimization/private-check.json
.venv/bin/python scripts/verify_containers.py --project fraud-opt-demo-check \
  --output artifacts/phase18/optimization/demo-check.json
.venv/bin/python scripts/verify_containers.py --mlflow --project fraud-opt-mlflow-check \
  --output artifacts/phase18/optimization/mlflow-check.json
```

Verifiers stop their own containers and retain volumes. Normal startup/shutdown, security gates and backup procedures remain in the [Phase 18 guide](phase_18_containers.md).

## Observed before/after evidence

MacBook Air M2 / Docker Linux ARM64, 2026-12-28; same frozen bundle and two synthetic input rows, separate fresh database volumes. Disk usage is Docker's displayed disk-use figure; content size is `docker image inspect .Size`. Shared layers and retained old tags mean these are not host-space reclamation measurements.

| Measurement | Baseline | Optimized |
|---|---:|---:|
| API disk usage | 1.72 GB | 1.25 GB |
| API content bytes | 355,828,321 | 256,294,786 |
| Dashboard disk / content | 884 MB / 184,438,222 bytes | 884 MB / 184,436,509 bytes |
| Optional MLflow disk / content | 1.45 GB / 314,368,523 bytes | 1.45 GB / 314,368,555 bytes |
| Private E4 Compose readiness | 36.57 s | 41.74 s |
| First two-row HTTP scoring | 22.38 ms | 27.28 ms |
| Median five exact retries | 1.31 ms | 1.40 ms |
| API memory after recreation | 691.5 MiB | 590.6 MiB |
| Dashboard memory after recreation | 70.95 MiB | 70.58 MiB |

API content decreases **28.0%**; displayed disk usage decreases approximately **27%**. Other image differences are build metadata/byte-level noise, not meaningful dependency savings. These single runs include health-check polling and host scheduling effects; they are not p95/peak or controlled capacity estimates. Startup and latency did not improve in these observations. Do not attribute their differences solely to dependency removal or bytecode policy.

The baseline and optimized Linux E4 outputs are **exactly equal** for logits, probabilities and review flags. Native versus optimized Linux maximum differences remain 2.384185791015625e-7 logits and 1.4901161193847656e-8 probability, with identical flags. All 43 frozen bundle/checkpoint hashes match. No restricted historical dataset was scored or reimported.

Focused native regression: **57 passed, 3 optional live tests skipped**. Separate isolated live suite: **58 passed, zero skipped**, including Alembic, PostgreSQL/Neo4j, synthetic historical-import resumption/duplicate prevention, six graph modes and HTTP E4 restart replay. Import-blocking regression confirms serving modules load without Polars/Scikit-learn/SciPy even in the full native environment; missing offline evidence support returns an explicit unavailable result. Ruff, formatting and scoped pre-commit passed.

All three final scans use the same cached Trivy advisory database as the baseline: **53 unfixed HIGH package findings each, zero CRITICAL and zero fixable HIGH**. Existing scan policy passes, but these vulnerabilities remain OPEN. Dependency optimization does not accept those risks or approve model deployment.

DVC still reports **15 stale dependency-only stages**. The lazy import edits additionally affect fingerprints for `e4_inference_bundle` and `e4_inference_verify`; no changed outputs are reported. Root `pyproject.toml`, `uv.lock`, DVC files and native startup scripts are unchanged. No `dvc repro` or `dvc commit` was run. This is bounded serving parity evidence, not full-data pipeline reproduction.

These checks were pending at the dependency-only increment. Subsequent [serving benchmarks](phase_18_serving_optimization.md) measured brief concurrency/resource workloads, and the [portfolio gallery](application_gallery.md) verified actual-browser navigation, scoring and graph fit/zoom. AMD64 execution, long soaks and production-scale browser/load behavior remain unverified. Existing services/volumes are never targets of the isolated checks; prior image tags and review volumes remain retained. No commit, push, publication, deployment, model refit or Docker pruning occurred.

Both optimized E4 and synthetic stacks passed all five Streamlit AppTest pages, all six graph modes, SQL/graph persistence and exact retry after full recreation. Synthetic scoring populated the review queue. Optional MLflow health and synthetic experiment persistence also passed across restart. All verification containers were stopped with their volumes retained. At the final read-only check, the original `fraud-neo4j` was stopped with exit code 0 and no OOM flag; this task issued no stop/start command for that shared container.
