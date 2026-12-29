# Graph-Based Financial Fraud Detection

A production-oriented financial fraud detection project combining machine learning, heterogeneous graph neural networks, adversarial robustness, Model Risk Management and MLOps.

Phases 1–6 and Phase 7A–7E.2 technical work are complete as an offline experimental system using the IEEE-CIS dataset. XGBoost and the HGNN architecture, temporal sampling, training pipeline and bounded CUDA verification are implemented. Phase 7E.3, 7E.4 and 7F are deferred. [Phase 8A](docs/phase_8a_agaep_architecture.md) specifies AGAEP-HGNN; [Phase 8B](docs/phase_8b_agaep_generator.md) implements edge-type scores, [Phase 8C](docs/phase_8c_differentiable_perturbation.md) adds paired budgeted gates, [Phase 8D](docs/phase_8d_adversarial_training.md) implements bounded alternating training, and [Phase 8E–8G](docs/phase_8eg_gpu_readiness.md) integrates DVC, MLflow and guarded remote execution. The production PyG architecture remains experimental; later standalone Kaggle evidence is linked below.

The [project overview](docs/project_overview.md) owns the architecture, stack and approved 18-phase roadmap. The [validation policy](docs/project_validation_policy.md) owns evaluation and promotion gates. No feature, threshold or model is approved for production, and all 15 model risks remain open.

The [Phase 16 dashboard](docs/phase_16_dashboard.md) provides five API-only Streamlit pages and an interactive heterogeneous graph explorer. It uses the [Phase 15 backend](docs/phase_15_backend.md) and frozen [Phase 14 E4 bundle](docs/phase_14_mlops_inference.md). The later standalone Kaggle checkpoints and evaluation evidence are documented in [Phase 9](docs/phase_9bc_comparative_evaluation.md); they remain separate from the PyG training architecture described above.

## Containerized application (Phase 18)

See the [Phase 18 guide](docs/phase_18_containers.md) for private E4 mounts, isolated volumes, optional MLflow, CI/CD, backup and recovery. Default Compose mode is a clearly labeled synthetic demo with no restricted artifacts:

```bash
.venv/bin/python scripts/configure_compose.py
docker compose --env-file .env.compose.example build api dashboard
docker compose --env-file .env.compose.example up -d --wait --wait-timeout 300
# Dashboard: http://127.0.0.1:18501
# Stop without deleting volumes:
docker compose --env-file .env.compose.example down --timeout 45
```

## Local fraud intelligence dashboard

With the existing PostgreSQL database, Neo4j container and frozen bundle available, configure once and launch:

```bash
.venv/bin/python scripts/local_app.py configure
./scripts/start_local.sh
# Later:
./scripts/stop_local.sh
```

Open `http://127.0.0.1:8501`. See the [local application guide](docs/local_application.md) for locked dependency setup, secure credentials, logs and recovery. Startup preserves the imported graph and shared databases. Public demonstrations require separate synthetic data; model artifacts and private graph data remain outside Git.

## Project Documentation

| Document | Description |
|---|---|
| [Project Overview](docs/project_overview.md) | Objectives and development roadmap |
| [Technical Specification](docs/technical_specification.md) | Models and technical architecture |
| [Technical Decisions](docs/technical_decision.md) | Implementation decisions |
| [Model Validation Policy](docs/project_validation_policy.md) | Risk management and validation controls |

## Development Setup

Prerequisites:

- Git.
- Python version compatible with pyproject.toml.
- uv package manager.

Install development dependencies:

```bash
uv sync --locked --group dev --group ingestion --group eda --group feature-engineering --group xgboost-cpu --group training --group backend --group dashboard
```

Run tests and code quality checks:

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

This installs the locked CPU development, XGBoost and Torch/PyG graph-test environment. Use the locked environment for the commands below; notebook execution is optional. Local MLflow SQLite databases and artifacts belong under ignored `models/` or an external directory.

## Phase 2 data ingestion

Place the five original IEEE-CIS CSV files in `data/raw/` without editing them. `data/raw.dvc` tracks their checksums; neither raw files nor generated artifacts belong in Git. No DVC remote is configured.

```bash
uv sync --group dev --group ingestion
dvc repro -s ingest
dvc repro -s ingest  # skips when inputs and code are unchanged
dvc status
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

The ingestion stage scans CSVs lazily with complete typed schemas, checks the official headers with Pandera, and aggregates row-level quality checks with Polars. The submission template is checked against test IDs. Duplicate IDs, missing mandatory values, invalid target/amount/time values, orphan identity rows and changed join cardinality stop the stage. Optional-column missingness is recorded as warnings; no rows are dropped or imputed. An empty identity file is permitted and produces a warning.

The stage writes Zstandard Parquet to `data/interim/` and records row counts, missingness, fraud count, source SHA-256 values, runtime, peak process RSS and artifact sizes in `ingestion_metrics.json`. The left join retains every transaction in source order and adds `identity_available`. Test identity names are normalized from `id-XX` to `id_XX`; test data remains unlabelled.

DVC uses `reflink,hardlink,copy` cache types. Reflinks or hardlinks may reduce physical duplication, depending on the filesystem; check actual disk use locally. The pipeline scans only the columns required by each check and streams Parquet writes, but full-width quality summaries and joins still use memory. For a small ingestion-only environment, use `uv sync --no-default-groups --group ingestion`; DVC and test tools are in the development group.

## Phase 3 temporal splits

`dvc repro -s temporal_split` produces `data/splits/{train,validation,test}.parquet` and `data/splits/split_metrics.json` from the labelled merged train artifact. See [temporal split method and leakage policy](docs/phase_3_temporal_splitting.md). The unlabelled Kaggle test file is outside this stage.

## Phase 3B notebook analysis

The Phase 3B EDA notebooks are [01_data_profiling.ipynb](notebooks/eda/01_data_profiling.ipynb), [02_missingness_analysis.ipynb](notebooks/eda/02_missingness_analysis.ipynb), [03_univariate_analysis.ipynb](notebooks/eda/03_univariate_analysis.ipynb), [04_bivariate_analysis.ipynb](notebooks/eda/04_bivariate_analysis.ipynb), [05_multivariate_analysis.ipynb](notebooks/eda/05_multivariate_analysis.ipynb), [06_statistical_analysis.ipynb](notebooks/eda/06_statistical_analysis.ipynb), [07_temporal_analysis.ipynb](notebooks/eda/07_temporal_analysis.ipynb), [08_entity_analysis.ipynb](notebooks/eda/08_entity_analysis.ipynb), [09_population_and_drift.ipynb](notebooks/eda/09_population_and_drift.ipynb) and [10_eda_summary.ipynb](notebooks/eda/10_eda_summary.ipynb). Notebooks 01–08 use training only; Notebook 09 uses validation for predefined population checks; Notebook 10 reads prior reports. Phase 3B analysis is complete. Findings, execution instructions and model risk notes are in [Phase 3B EDA](docs/phase_3b_eda.md). Notebook dependencies are isolated in the `eda` uv group; interactive EDA is outside mandatory DVC reproduction.

## Phase 4 feature pipeline

With the verified chronological training split and its manifest present, install the locked CPU feature group and reproduce only the three feature stages:

```bash
uv sync --locked --group feature-engineering
dvc repro -s fit_preprocessing
dvc repro -s historical_features
dvc repro -s model_features
dvc status
```

The stages fit numerical/category parameters on training only, compute strictly prior historical features, then assemble proposed XGBoost, HGNN and AGAEP-HGNN matrices. DVC tracks artifact hashes and dependency lineage; notebooks are optional explanations. On restricted macOS setups, set `DVC_SITE_CACHE_DIR` to a writable temporary directory before DVC commands. No DVC remote is configured. See the [Phase 4 architecture and DVC lineage](docs/phase_4a_preprocessing_architecture.md).

## Continuous integration

[GitHub Actions CI](.github/workflows/ci.yml) runs on pull requests and pushes to `main` or `feature/**`. One Ubuntu AMD64 CPU job installs Python 3.11 and the locked development, ingestion, EDA, feature, `xgboost-cpu`, `training`, `backend` and `dashboard` groups with uv cache reuse; it runs Ruff lint/format and all Pytest tests, including graph leakage and synthetic DVC checks. The runner uses a writable temporary DVC site cache. The job also checks XGBoost and Optuna imports. No IEEE-CIS data, DVC remote or GPU is needed.

Run the same gates locally with `uv sync --locked --group ingestion --group eda --group feature-engineering --group xgboost-cpu --group training --group backend --group dashboard`, `uv run --no-sync ruff check .`, `uv run --no-sync ruff format --check .` and `uv run --no-sync pytest -q`. Local macOS and CI Linux use the same lockfile but platform-specific wheels. Pytest prints test counts; line coverage reporting awaits an approved coverage dependency. Full-data DVC reproduction, security checks and deployment automation remain outside CI.

## Phase 5 XGBoost benchmark

The [Phase 5E comparison](docs/phase_5e_xgboost_comparison.md) owns the eight-candidate results and limitations. The [Phase 5F guide](docs/phase_5f_xgboost_dvc.md) owns benchmark reproduction, MLflow access and frozen artifact evidence. The reproduced ten-feature unweighted model has validation AP **0.38966**; this is an experimental reference, not a production champion. Calibration, threshold selection, independent internal-test evaluation and graph comparison remain pending.

| Phase | Optional experiment command | Educational notebook |
|---|---|---|
| 5A: synthetic CPU interface | See notebook | [Environment](notebooks/modeling/01_xgboost_environment.ipynb) |
| 5B: eight-feature baselines | `uv run --no-sync python -m fraud_detection.models.training` | [Baseline](notebooks/modeling/02_xgboost_baseline.ipynb) |
| 5C: ten-feature expansion and ablations | `uv run --no-sync python -m fraud_detection.models.ablation` | [Ablation](notebooks/modeling/03_xgboost_feature_ablation.ipynb) |
| 5D: training-only temporal Optuna search | `uv run --no-sync python -m fraud_detection.models.optimization` | [Optimization](notebooks/modeling/04_xgboost_optimization.ipynb) |
| 5E: frozen comparison, without retraining | `uv run --no-sync python -m fraud_detection.models.comparative` | [Comparison](notebooks/modeling/05_xgboost_comparative_evaluation.ipynb) |
| 5F: fixed benchmark DVC pipeline | `uv run --no-sync dvc repro xgboost_benchmark_evaluate` | [Reproduction guide](docs/phase_5f_xgboost_dvc.md) |

These commands require the locked CPU environment and their prior phase artifacts. Training and optimization commands create or resume experiments; they are not routine cleanup checks. Keep the internal test split reserved for final evaluation. Phase 5D's sampler-resumption duplicates and missing historical metadata remain documented in the comparison guide.

## Current status and maintenance

Use the [project overview](docs/project_overview.md#7-development-roadmap) for the Phase 7 status and deferred compute strategy, and [AGENTS.md](AGENTS.md) for engineering workflow. Phase documents and executed notebooks preserve evidence from their named stage; earlier statements about pending work must be read in that historical context.

The [Phase 7E.2 verification](docs/phase_7e2_cuda_verification.md) records bounded T4 recovery and experiment transfer. Computational constraints defer standalone full HGNN training until AGAEP-HGNN development is complete. The planned sequence is supervised discriminator pretraining, preservation of its baseline checkpoint, adversarial training from that checkpoint, then comparative evaluation under matched chronological controls. All 15 model risks remain open.

## Intended Use

This project is intended for educational, portfolio and experimental model development purposes.

It is not an independently validated financial institution fraud decisioning system.
