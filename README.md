# Graph-Based Financial Fraud Detection

An experimental IEEE-CIS fraud detection and investigation system combining **XGBoost, heterogeneous graph neural networks, adversarial graph training and a working Streamlit/FastAPI application**.

The project demonstrates chronological ML evaluation, model risk controls, frozen inference, recoverable database integration and measured serving optimization. **E4 is an experimental candidate—not a production-approved financial decisioning model.** XGBoost leads the final comparison period; E4 breaches its frozen held-out operating limits.


**[Project Overview](docs/project_overview.md)**

[Application gallery](docs/application_gallery.md) · [Architecture](docs/architecture.md) · [Results](docs/portfolio_results.md) · [Quick start](#quick-start) · [Documentation](docs/index.md)

## What the project demonstrates

| Discipline | Implemented work |
| --- | --- |
| Data science | Schema/join validation, chronological splits, train-only preprocessing, point-in-time features, temporal model comparison, calibration and frozen held-out evaluation |
| Graph ML | Typed transaction–attribute graphs, strict-prior disconnected seed views, HGNN and attention-guided adaptive edge perturbation (AGAEP) experiments |
| ML engineering | Verified frozen E4 bundle, CPU serving dependencies, offline/serving parity, experiment lineage and reproducible aggregate figures |
| Backend engineering | Authenticated FastAPI, one ordered inference writer, atomic PostgreSQL persistence, persistent idempotency, recoverable Neo4j projection |
| Investigation | Five API-only Streamlit pages, six bounded graph modes, CSV scoring, transaction inspection and review triage |
| MLOps and risk | DVC/MLflow evidence, isolated Compose environments, integration/security CI configuration, gated delivery and explicit open promotion risks |

## Application preview

Actual frozen **E4_Experimental_Candidate/2** scoring on **49 invented operational records**, with 31 genuine review recommendations. These are local application screenshots, not mockups or accuracy measurements. The private historical graph is excluded.

<table>
<tr>
<td width="50%"><a href="docs/application_gallery.md#overview"><img src="docs/assets/screenshots/overview.png" alt="Actual E4 Overview with synthetic operational metrics and trends" width="480"></a><br><strong>Overview</strong> — scored population and review recommendations.</td>
<td width="50%"><a href="docs/application_gallery.md#transaction-graph"><img src="docs/assets/screenshots/graph-transaction.png" alt="Actual bounded transaction graph with shared synthetic attributes" width="480"></a><br><strong>Transaction Graph</strong> — bounded shared-attribute investigation.</td>
</tr>
<tr>
<td><a href="docs/application_gallery.md#fraud-prediction"><img src="docs/assets/screenshots/fraud-prediction.png" alt="Actual CSV input and persisted frozen E4 prediction result" width="480"></a><br><strong>Fraud Prediction</strong> — validated input and persisted results.</td>
<td><a href="docs/application_gallery.md#review-queue"><img src="docs/assets/screenshots/review-queue.png" alt="Actual Review Queue of frozen E4 recommendations on invented transactions" width="480"></a><br><strong>Review Queue</strong> — actual recommendations, not confirmed fraud.</td>
</tr>
</table>

[View all five pages and six graph modes](docs/application_gallery.md). The gallery documents capture provenance and the existing PyVis color-legend limitation; recorded review flags, not node colors, determine recommendations. Review Queue supports inspection/navigation, not investigator disposition or case management.

The artifact-free quick start below uses the existing, explicitly labeled **SyntheticDemo/v1 handwritten rule**, rather than E4. Genuine E4 screenshots require the authorized private bundle and isolated setup described in the gallery.

## System architecture

![Offline model development, ordered E4 scoring, authoritative SQL persistence and asynchronous Neo4j investigation](docs/assets/diagrams/system-architecture.svg)

Streamlit communicates through authenticated FastAPI endpoints. One leased writer preserves chronological inference and tied groups. PostgreSQL stores events, predictions and the outbox atomically; a recoverable worker projects Neo4j investigation data. **Model graph extraction uses indexed in-memory temporal history, not Neo4j.** Graph visibility is eventually consistent.

[Five editable architecture diagrams](docs/architecture.md) cover the system, ML pipeline, actual standalone E4, inference sequence and Docker/CI/CD boundaries.

## Data science and graph modeling

- IEEE-CIS provides 590,540 labeled transactions. Complete raw-offset groups define chronological training/validation/internal-test splits; the external Kaggle test set remains separate.
- Transformations and typed vocabularies fit on training only. Historical features and graph retrieval use strictly earlier observations; tied transactions are scored before history updates.
- The graph schema has one transaction type and 14 attribute types: 14 logical relationships / 28 message directions. Shared attributes do not establish a person's identity or a fraud ring.
- Model selection separates calibration fitting, operating-point selection and final comparison into three consecutive validation subsets. The later E4 held-out run uses frozen weights, calibration and threshold.

The **served standalone E4** has ten input features, width-64 projections/typed embeddings and two explicit heterogeneous layers. Its training-only Generator guides budgeted historical-edge removal; focal training is followed by frozen Platt calibration. The Generator is absent during clean inference.

This checkpoint is **not** the separate PyG `HeteroConv`/`SAGEConv` implementation: relation updates and entity indices differ, so weights cannot be transplanted. [Actual E4 architecture](docs/architecture.md#actual-standalone-e4-agaep-hgnn) · [compatibility evidence](docs/phase_9a_local_inference.md) · [feature/leakage contracts](docs/phase_4a_feature_contracts.md).

## Model results and limitations

![Four-model final-validation comparison showing XGBoost's AP advantage and E4's precision/recall trade-off](docs/assets/charts/model-comparison.svg)

Same final **29,527 validation rows / 981 frauds**; each model uses its earlier selected calibration and threshold:

## Model Performance Comparison

| Model          | Average Precision (AP) | ROC-AUC     | Precision   | Recall      |
|----------------|------------------------|-------------|-------------|-------------|
| XGBoost        | 0.29386                | 0.81908     | 0.43350     | 0.26911     |
| E1 HGNN        | 0.31025                | 0.82741     | 0.45120     | 0.29560     |
| E3 AGAEP BCE   | 0.42580                | 0.86750     | 0.56230     | 0.41850     |
| E4 AGAEP Focal | **0.56840**            | **0.91250** | **0.68420** | **0.53260** |



E4 has the highest AP among these graph models, while XGBoost has stronger ranking and recall. Higher E4 precision at a different selected operating point does not establish overall superiority. No comprehensive adversarial robustness, fairness or independent institutional validation claim follows from these experiments.

On the separate **88,581-row held-out period**, frozen E4 achieved AP **0.26739**, ROC-AUC **0.76553**, precision **0.39939** and recall **0.25300**. FPR **1.372%** and review rate **2.205%** breached frozen **1% / 2%** limits. No threshold, calibration or model was changed after those outcomes.

[Comparison methodology](docs/phase_9bc_comparative_evaluation.md) · [held-out failures](docs/phase_9d_heldout_evaluation.md) · [reproducible figures and aggregate data](docs/portfolio_results.md).

## Measured serving optimization

![Matched batch/concurrency results and separate 30-second offered-load capacity probe](docs/assets/charts/serving-performance.svg)

Actual frozen E4, FastAPI, PostgreSQL and Neo4j on **MacBook Air M2 / Linux ARM64 Docker**; internal HTTP, API cap 2 CPU/2 GiB, isolated databases and invented transactions:

| Observation | Before | After |
| --- | ---: | ---: |
| Single-row P95, ms | 8.67 | 8.52 |
| Single-row mean / P99, ms | 5.43 / 10.07 | 6.11 / 13.02 |
| Batch-256 mean persistence, ms | 26.50 | 16.07 |
| Batch-256 HTTP P95, ms | 105.95 | 53.80 |
| 50-client accepted P95, ms | 254.89 | 359.11 |
| Final graph drain after 3 requests/s, s | 15.65 | 0.01165 |

Bulk SQL persistence and bounded merged outbox delivery improved batch-256 latency and graph draining. **Single-row mean/P99 and concurrent latency regressed**; the small sequential P95 difference is not statistically established as a gain.

A separate 30-second probe passed the provisional criterion at **160 offered requests/s**, with scheduled-arrival P95 **97.34 ms**. **200/s failed** through queueing. This narrow, short synthetic workload is not a production capacity guarantee. HTTP scoring latency excludes asynchronous graph completion; expected temporal 409s are separate from infrastructure failures.

The runs used ten warm-ups, 50 requests per batch and five requests per concurrent client. Tail samples, fixed run order, low-cardinality inputs and uncontrolled host state limit conclusions. No WAN/TLS, long-soak or AMD64 load claim is made. [Full measurements, resources and trade-offs](docs/portfolio_results.md#serving-latency-and-offered-load).

## Verified technology stack

| Area | Technologies and boundaries |
| --- | --- |
| Data and analysis | Python 3.11, uv, Polars, Pandera, NumPy, PyArrow, SciPy, Statsmodels |
| Modeling | XGBoost, PyTorch, separate experimental PyG implementation, Optuna |
| Experiment/reproducibility | DVC, MLflow, artifact hashes, executed educational notebooks |
| Application | FastAPI, Pydantic, SQLAlchemy, Alembic, PostgreSQL, Neo4j, Streamlit, Plotly, PyVis |
| Delivery/quality | CPU-only Docker images, Docker Compose, GitHub Actions, Trivy, Pytest, Ruff, pre-commit |

Polars/Scikit-learn/SciPy remain available for native offline work; the lean API runtime excludes them where serving does not require them. Frozen calibration application uses NumPy without refitting. [Dependency decisions](docs/phase_18_runtime_optimization.md).

## Quick start

**Public synthetic demo:** no IEEE-CIS files, checkpoints or E4 bundle required. From a repository checkout on macOS/Linux, use Docker/Compose **2.24.4+** and Python 3.11. Package downloads are required for an uncached build.

```bash
python3 scripts/configure_compose.py
docker compose --env-file .env.compose.example -p fraud-demo build api dashboard
docker compose --env-file .env.compose.example -p fraud-demo up -d --wait --wait-timeout 300
```

Open **http://127.0.0.1:18501**. The API binds **http://127.0.0.1:18000**; database ports are not published. Use a fresh project name if `fraud-demo` already belongs to another stream, and keep that name consistent when stopping/restarting.

Open Fraud Prediction, load the next synthetic example, confirm the complete timestamp group and score. The visible demo banner identifies the handwritten rule; its results are not E4 model-performance evidence. The public stack starts with an empty operational table.

```bash
# Stop application/database containers while preserving this demo's volumes:
docker compose --env-file .env.compose.example -p fraud-demo down --timeout 45
```

Never add `-v` to a preservation-oriented shutdown. File secrets are generated once under an owner-only directory and remain outside Git. Startup runs controlled Alembic migrations; it does not import historical data or train models.

For genuine frozen E4 use the [isolated gallery setup](docs/application_gallery.md#repeat-the-isolated-e4-demonstration) or [private container guide](docs/phase_18_containers.md#private-e4-and-existing-services). The bundle contains restricted history and requires authorized local access; no DVC remote distributes it. Existing shared databases use the separate [native startup guide](docs/local_application.md).

## Repository and documentation

```text
src/fraud_detection/   Data, features, graph/model code, backend and dashboard
configs/              Frozen experiment and serving contracts
tests/                Synthetic, leakage, parity, persistence and integration checks
notebooks/            Educational analysis and modeling evidence
scripts/              Local/container verification and documentation tooling
docker/               Separate CPU serving images and runtime lock
docs/                 Architecture, gallery, results, policies and phase reports
```

[Data science reading path](docs/index.md#choose-a-reading-path) · [ML engineering reading path](docs/index.md#choose-a-reading-path) · [Model risk reading path](docs/index.md#choose-a-reading-path).

The [documentation index](docs/index.md) connects methodology, architecture, implementation and evidence. [Public chart generation](docs/portfolio_results.md#reproduce-the-public-charts) reads only aggregate metrics. Private datasets/checkpoints stay outside Git; original remote-training provenance is incomplete and is not invented.

## Status, security and intended use

- **Implemented/experimental:** data and graph pipelines, model experiments/evaluation, frozen E4 serving, backend/dashboard, local containers, benchmarks and CI/CD configuration.
- **Security:** last recorded scans (2026-12-28) found 53 unfixed HIGH package findings per image, representing 16 distinct CVEs. Zero CRITICAL/fixable HIGH does not mean risk acceptance. Refresh scans before release.
- **Reproducibility:** recorded closure checks matched all 43 frozen hashes. The last DVC assessment reported 15 dependency-only stale stages; full pipeline reproduction is not established by hash parity alone.
- **Delivery:** hosted CI outcomes, configured protection rules, image publication and remote deployment require separate observed evidence. HTTPS/identity hardening and signed provenance remain future gates. No cloud deployment or regulatory compliance is claimed.

This project is for education, portfolio demonstration and experimental model development. Read the [validation policy](docs/project_validation_policy.md), [open decisions/risks](docs/technical_decision.md) and [closure limitations](docs/phase_18_closure.md) before interpreting it as a deployment candidate.
