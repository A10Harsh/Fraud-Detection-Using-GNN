# Local application startup (Phases 15/16)

Prerequisites: Docker Desktop, the existing `fraud-neo4j` container, Homebrew PostgreSQL with database `fraud_detection`, and the private frozen Phase 14 E4 bundle. Use the existing ARM64 `.venv`; when provisioning an environment, run `uv sync --locked --group backend --group dashboard`. The scripts use `.venv/bin/python` directly and do not install or update dependencies.

From the repository root, configure once in the terminal that already exports `FRAUD_NEO4J_PASSWORD`:

```bash
.venv/bin/python scripts/local_app.py configure
./scripts/start_local.sh
```

If the password is not exported, configuration prompts without echo. It reuses the existing Neo4j password and generates an API key. Configuration refuses to overwrite `.env`. This ignored file is created with mode `0600`; edit it privately for different credentials. `.env.example` documents supported assignments. Values are literal shell-quoted strings: no expansion, commands, `export` statements or multiline values. Exported variables take precedence over `.env`. Never print, commit or paste secrets into chat.

Open the dashboard at **http://127.0.0.1:8501**. The authenticated API is **http://127.0.0.1:8000**; `/health` is public, `/ready` requires the API key, and API docs are disabled. Both applications bind only to loopback. The dashboard receives API credentials only. Keep this private training graph on a private workstation.

```bash
./scripts/stop_local.sh
```

Startup checks Docker, starts only the existing Neo4j container if stopped, checks PostgreSQL/Bolt connectivity, applies pending Alembic migrations and waits for authenticated API readiness before starting Streamlit. Bundle checksums, availability and persisted prediction replay are verified by the existing backend lifespan before readiness. It never creates databases/containers, imports historical data, retrains or changes E4. Stop affects application processes only; shared databases and their data remain intact.

An owner-only supervisor lease prevents duplicate launchers. Repeated start/stop is safe. Occupied ports 8000/8501 cause refusal without killing their owners. A startup failure or either application's exit stops both children. Startup cancellation also stops its supervisor. Shutdown allows graceful termination, then kills an unresponsive owned child after 20 seconds. Restart uses the same SQL stream and frozen bundle; replay disagreement blocks readiness.

Private logs and process records are under ignored `artifacts/local/`: `launcher.log`, `api.log`, `dashboard.log`. Logs append across runs. Startup diagnostics suppress dependency exception contents that could include credentials. Inspect logs privately; do not share complete diagnostics containing local transaction details. Resolve port owners, service availability or credentials before retrying. Do not delete process records while the application is running. Dependency setup requires `uv` in your own shell; it was absent from the agent's PATH, so verification used the installed `.venv` without changing the lockfile.

## Observed verification — 2026-12-28

- PostgreSQL migration `0015_backend` and all five application tables verified (plus `alembic_version`).
- Initial Neo4j counts matched 413,378 transactions, 15,196 entities and 4,019,931 relationships. No historical import ran.
- The original six pages executed through Streamlit AppTest against the live local API; graph loading and synthetic form scoring/exact retry passed. Two synthetic operational rows were retained, adding two graph relationships. These are verification records, not measured model performance.
- All six graph modes responded under 50-node/100-edge bounds. Fraud Network was empty because no recorded verification prediction recommended review; no flags were fabricated.
- Before its removal from the dashboard, Model Performance loaded verified evidence and correctly displayed the existing held-out FPR/review constraint failures. All model risks and experimental restrictions remain unchanged.
- Graceful/repeated stop, repeated start, occupied-port refusal and restart replay passed; PostgreSQL/Neo4j stayed available and the bundle hash was unchanged. Applications were left running.
- Focused Pytest: 33 passed, two dedicated-service gates skipped; seven launcher tests passed again after final changes. Scoped Ruff lint/format, shell syntax, whitespace, secret-output scan and file-permission checks passed. Hosted CI and repository-wide owner checks were not run.
- See [Phase 15](phase_15_backend.md) for temporal/idempotency contracts and [Phase 16](phase_16_dashboard.md) for graph semantics. AppTest does not verify browser canvas interaction or concurrent-user capacity.

No notebook is required for this maintenance task. Repository-wide owner checks and hosted CI remain separate from focused local verification. This work does not begin Phase 17 or Phase 18 deployment. See the [pre-commit review](local_verification.md) for Compose applicability, dependency/DVC findings and isolated integration-test requirements.

Containerized serving is now documented separately in [Phase 18](phase_18_containers.md). Native startup scripts and existing databases remain independent.
