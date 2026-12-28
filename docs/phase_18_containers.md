# Phase 18 — Containers, orchestration and delivery

## Scope and boundaries

Phase 18 adds CPU serving containers and delivery configuration around the existing Phase 14–16 experimental system. It does not approve E4, retrain/recalibrate it, resolve held-out operating-constraint failures or implement Phases 10–13/17. The owner retained **five dashboard pages**; all six graph modes remain. Native [local startup](local_application.md) scripts are preserved.

```mermaid
flowchart LR
  U[Loopback browser] --> D[Non-root Streamlit]
  D --> A[Non-root FastAPI: one writer]
  B[Read-only private E4 bundle] --> A
  M[One-shot Alembic migration] --> P[(PostgreSQL volume)]
  A --> P
  A --> N[(Neo4j volume: investigation only)]
  L[Optional private MLflow] --> V[(Separate tracking volume)]
```

Targeted [serving optimization](phase_18_serving_optimization.md) improves request persistence and outbox delivery without changing inference ordering or schemas.

Reusable [E4 load benchmarking](phase_18_benchmarking.md) and its measured [performance report](phase_18_performance.md) cover the optimized runtime.

The subsequent [runtime optimization](phase_18_runtime_optimization.md) records the current smaller API dependency set and updated measurements. Measurements below are the original Phase 18 baseline.

## Images and dependency lineage

`docker/Dockerfile.api` and `docker/Dockerfile.dashboard` use multi-stage builds, pinned Python/uv image digests, UID/GID 10001, exec-based entrypoints, health checks and SIGTERM shutdown. API installs only the serving group; dashboard contains no Torch or database drivers. Runtime images exclude uv, build caches, raw data, notebooks, checkpoints and training libraries. `.dockerignore` allowlists the context; restricted artifacts never enter Docker builds.

`docker/runtime/pyproject.toml` and `uv.lock` are a **separate Linux Python 3.11 CPU serving environment**. Existing Python 3.11 package versions are constrained from the root lock, with official CPU-only Torch 2.15.0 wheels for AMD64/ARM64. Builds export the checked uv lock and install with required SHA-256 hashes. This preserves the root training lock; dependency changes require reviewing both environments. Changes to serving code can still invalidate existing DVC fingerprints; do not refresh DVC state without reproduction evidence.

`UV_OFFLINE=true` is an optional build argument. If Docker cannot reach package servers, prefetch hash-verified target wheels on the host with `scripts/cache_container_wheels.py`. Only `.whl` files enter the builder; none remain in final images. The generated wheel cache is ignored by Git. On the verified Mac ARM64 host, the offline build commands were:

```bash
.venv/bin/python scripts/cache_container_wheels.py --arch arm64
docker compose --env-file .env.compose.example build --build-arg UV_OFFLINE=true api dashboard
```

Use `--arch amd64` on an AMD64 target; CI builds both architectures natively.

## First startup — isolated synthetic demo

Run from the repository root, with Docker Desktop/Engine and Compose supporting `!override` (2.24.4+). No existing services are stopped or attached. The native application's `.env` is not used:

```bash
.venv/bin/python scripts/configure_compose.py
# Optional: copy .env.compose.example to .env.compose and edit nonsecret settings.
docker compose --env-file .env.compose.example config --quiet
docker compose --env-file .env.compose.example build api dashboard
docker compose --env-file .env.compose.example up -d --wait --wait-timeout 300
```

Open **http://127.0.0.1:18501** (dashboard), **http://127.0.0.1:18000** (API). Database ports are not published. All named volumes are project-scoped; there are no fixed container names or external volumes. Compose does not mount `fraud-neo4j` or the Homebrew PostgreSQL storage.

Default mode is explicitly `synthetic`: a handwritten amount rule using invented history, version `SyntheticDemo/v1`, threshold 0.5, **not E4 or measured model performance**. It exercises the same temporal validation, persistence, outbox, graph and replay plumbing. Do not mix demo and E4 streams in one PostgreSQL database. Use distinct Compose project names/volumes.

Credentials are created once under owner-only `docker/secrets/` and passed as read-only file secrets. Files are mount-readable by container UID 10001, protected on the host by the parent directory's `0700` mode. Compose file secrets are local bind mounts, not an encrypted secret manager; Docker/host administrators can read them. Existing secret sets are preserved; partial sets fail rather than rotate passwords attached to persisted volumes. Never print secrets or run shell tracing around them.

Startup waits for PostgreSQL, runs one controlled Alembic job, waits for Neo4j and authenticated API readiness, then starts Streamlit. API uses one Uvicorn worker and the existing PostgreSQL writer lease. Outbox delivery and replay semantics remain [Phase 15](phase_15_backend.md). Migration failure blocks API startup. Scaling API writers is deliberately unsupported.

## Private E4 and existing services

Mount the authorized frozen bundle read-only with its expected SHA-256. It is never embedded in an image or CI artifact:

```bash
FRAUD_BUNDLE_PATH="$PWD/artifacts/phase14/e4_inference_bundle.zip" \
docker compose --env-file .env.compose.example -p fraud-private \
  -f compose.yaml -f compose.private.yaml up -d --wait --wait-timeout 300
```

The entrypoint checks the outer digest; the original loader checks internal hashes/contracts before readiness. Private mode has its own fresh managed databases by default. Historical inference context comes from the immutable bundle; Neo4j is separate investigation state. No automatic historical graph import exists. Restoring/importing a private graph into these separate volumes is an explicit owner operation using the existing native ingestion/graph tooling and a reviewed admin connection/target. Ingestion dependencies are intentionally absent from the lean serving images.

`compose.external.yaml` optionally connects to existing host services instead. **Do not run this override during isolated verification.** Stop the native API writer first, supply the existing database role/password and existing Neo4j password in a separate secret directory, select private mode, then append `-f compose.external.yaml`. Set `FRAUD_EXTERNAL_DATABASE_USER` and `FRAUD_COMPOSE_SECRETS_DIR`; keep the same model/bundle/database stream. PostgreSQL must permit the Docker host connection. On Linux configure the Docker host gateway explicitly. This override disables managed database startup and permits host connectivity; it never creates/imports historical data. Never attach one Neo4j data volume to two running servers.

To enable tracking, build it explicitly with `docker compose --env-file .env.compose.example --profile mlflow build mlflow`, then add `--profile mlflow` to startup. The optional image updates vendor OS packages and hash-pins its setuptools security update; the root training lock is unchanged. `--profile mlflow` uses one server worker, bounded numerical-library threads and a 2 GiB memory ceiling. It builds `docker/Dockerfile.mlflow` and starts a separate internal-only tracking service with its own volume. It is not a serving registry, receives no automatic model promotion and publishes no host port. Its unauthenticated API is restricted to the trusted internal network; do not expose it publicly.

## Verification and shutdown

```bash
# Synthetic E2E, five pages, six modes, full down/up and exact retry:
.venv/bin/python scripts/verify_containers.py --project fraud-phase18-review
# Separate private verification; mounts the real frozen bundle, uses synthetic requests:
.venv/bin/python scripts/verify_containers.py --project fraud-phase18-private-review \
  --private --output artifacts/phase18/private_verification.json
# Optional tracking health/persistence check:
.venv/bin/python scripts/verify_containers.py --mlflow --project fraud-mlflow-review \
  --output artifacts/phase18/mlflow_verification.json
# Stop containers while retaining database volumes:
docker compose --env-file .env.compose.example down --timeout 45
```

The verification script records startup, image sizes and point-in-time container memory under ignored `artifacts/phase18/`. Its smoke request persists two explicitly synthetic transactions and verifies exact replay after complete stack recreation. Measurements are bounded local observations, not capacity or p95 estimates. Browser canvas/physics remains a manual check.

Never use `down -v`, volume pruning or historical import as part of routine startup/shutdown. Keep secret files with persisted databases; generating new credentials does not reset an existing database password.

## CI and publishing

`.github/workflows/ci.yml` keeps Ruff/full synthetic Pytest checks and adds isolated PostgreSQL/Neo4j integration tests (including Alembic), ARM64/AMD64 image builds, Compose validation, five-page/six-mode synthetic E2E, volume/replay verification and Trivy scans. Any CRITICAL finding and any fixable HIGH finding block the container job. Full HIGH/CRITICAL reports are printed, including unfixed HIGH findings that remain OPEN for owner review; a passing gate is not proof of absence. Public CI never receives the E4 bundle or restricted dataset artifacts.

GHCR publishing remains disabled until the owner sets repository variable `FRAUD_PUBLISH_ENABLED=true` after reviewing the open vulnerability findings and protecting `ghcr-publishing`. It runs only after all CI jobs pass, on `main` pushes or published `vMAJOR.MINOR.PATCH` releases whose commit is reachable from `main`. Only the publishing job has `packages: write`; pull requests receive no publishing credentials. API, dashboard and optional MLflow images use `sha-<40-character-commit>` and optional release tags. Each missing multi-architecture image is staged as AMD64/ARM64 children; the exact local children pass the same scan policy before any new registry push. Child tags are reused on retry; no rebuild occurs between scan and push. Existing SHA manifests are rescanned for both architectures before reuse. Source/revision labels remain, but signed provenance/attestations are a future gate. Publishing refuses to replace an existing release digest and reuses existing SHA tags. Registry administrators can still overwrite tags outside this workflow; deployment always uses `@sha256` digests. No `latest` tag or automatic deployment is created.

The owner must configure repository/package visibility as private when appropriate and protect `main`, releases and the `ghcr-publishing` environment. Workflow files cannot enforce those server-side settings. Hosted results and registry pushes are only established when actually observed.

## Protected deployment, rollback and HTTPS

`deploy.yml` is **workflow_dispatch only**, restricted to `main`, an affirmative backup/migration review and repository variable `FRAUD_DEPLOY_ENABLED=true`. Configure the `fraud-production` GitHub environment with required independent reviewers, prevention of self-review and branch restrictions before enabling it. A dedicated trusted self-hosted runner labeled `fraud-deploy` must already exist. `FRAUD_DEPLOY_ROOT` points at a prepared private directory with versioned Compose manifests, `.env.compose`, secret files, the approved bundle and `images.env` recording the currently approved API/dashboard GHCR digests. Registry read access is managed on that host; no SSH/cloud credentials are embedded here.

Quiesce ingress for the maintenance window before dispatch. The deployment helper accepts this repository’s approved image namespace, pulls candidate digests before downtime, stops the old writer, runs the controlled migration, waits for candidate health and atomically records image selection. Failure restores prior application digests with `--no-deps` and checks API/dashboard plus authenticated graph health again. Rollback does not invoke either migration executable or recreate databases. Atomic image-metadata write failures also trigger rollback. It **never downgrades SQL schemas** or restores databases automatically: approve only backward-compatible migrations and rehearse restores before deployment. If rollback fails, stop traffic and recover manually from the last verified backup. No remote deployment or infrastructure provisioning has been executed by this phase.

`docker/nginx.future.conf` is an unactivated HTTPS/WebSocket template requiring managed certificates and an approved OIDC gateway. TLS alone does not authorize dashboard users: the server holds an API key capable of scoring. Keep loopback bindings until authentication/authorization, TLS renewal, secret rotation and proxy trust are verified. No proxy or identity infrastructure is provisioned.

## Backup and recovery

- PostgreSQL is authoritative. Back up with `pg_dump` inside the managed service into an access-controlled destination; include schema/version, bundle SHA, image digests and receipt metadata. Test restore in a separate database, never overwrite a live database for a drill.
- For a consistent Neo4j backup, stop writers/server and use `neo4j-admin database dump` or a documented offline volume snapshot. Protect graph dumps as restricted data. Preserve historical-import checkpoints and their source hashes privately.
- Neo4j operational records are recoverable from SQL outbox entries using the explicit Phase 15 requeue operation. Historical training projection needs a reviewed backup restore or explicit importer run; it is never reconstructed automatically.
- Back up file secrets and the private immutable bundle separately in an approved secret/artifact store. MLflow metadata/artifacts have their own volume and backup policy; they do not substitute for SQL or bundle backups.
- Restore into new project-scoped volumes first, run migrations/replay/readiness checks with approved compatible images, verify counts/hashes, then explicitly switch traffic. Retain previous volumes until recovery is accepted.

## Evidence and remaining gates

The [runtime optimization report](phase_18_runtime_optimization.md) records dependency decisions and original image-size comparisons. The [original performance report](phase_18_performance.md) preserves its baseline, and the [serving optimization report](phase_18_serving_optimization.md) records the paired benchmark, regressions and finite capacity boundary. These are local ARM64 observations, not production capacity or model approval.

See the [closure assessment](phase_18_closure.md) for the final scope audit, corrected host networking, exact-image publishing scan gate, rollback tests, dashboard decision, security findings and verification commands. The five-page dashboard and six graph modes are retained. All 43 frozen hashes remain unchanged; no data import, model refit or DVC refresh was performed.

The API, dashboard and optional MLflow scans still report 53 unfixed HIGH package findings each (16 distinct CVEs), zero CRITICAL and zero fixable HIGH. They remain OPEN pending owner review and vendor fixes; a passing CI gate is not risk acceptance. Refresh scans before release.

DVC reports 15 dependency-only stale stages, including old root-lock fingerprints and the reviewed lazy offline imports. No changed outputs were reported. Do not refresh DVC state without reproduction evidence.

Hosted AMD64/ARM64 CI, GHCR publishing, protected-environment configuration, remote rollout/rollback, browser canvas interaction and HTTPS/OIDC deployment remain unobserved or pending. Original model risks and production restrictions remain open. Local benchmark and review containers were stopped; databases and volumes were preserved.

Reference behavior follows [uv CPU PyTorch](https://docs.astral.sh/uv/guides/integration/pytorch/), [uv Docker](https://docs.astral.sh/uv/guides/integration/docker/), [Compose startup dependencies](https://docs.docker.com/compose/how-tos/startup-order/), [GHCR publishing](https://docs.github.com/en/actions/tutorials/publish-packages/publish-docker-images) and [GitHub environment protection](https://docs.github.com/en/actions/reference/workflows-and-actions/deployments-and-environments).
