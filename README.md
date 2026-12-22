# Graph-Based Financial Fraud Detection

A production-oriented financial fraud detection project combining machine learning, heterogeneous graph neural networks, adversarial robustness, Model Risk Management and MLOps.

## Overview

Traditional tabular fraud detection models primarily evaluate individual transaction features. Graph-based models can additionally learn relationships between transactions, cards, devices, addresses and email domains.

This project extends a previous academic fraud detection system into a reproducible and scalable machine learning application.

The objective is to evaluate whether graph learning and adversarial training provide meaningful improvements over a strong tabular benchmark.

## Key Objectives

- Financial fraud detection under severe class imbalance.
- Heterogeneous graph representation learning.
- Controlled adversarial robustness training.
- Leakage-controlled temporal evaluation.
- Model explainability and risk assessment.
- Reproducible MLOps pipelines.
- Transaction scoring and investigation.
- Monitoring and optimized containerized deployment.

## Dataset

The project uses the IEEE-CIS Fraud Detection dataset.

| Parameter | Details |
|---|---|
| Transactions | Approximately 590,540 |
| Fraud prevalence | Approximately 3.5% |
| Target | isFraud |
| Data sources | Transaction and identity datasets |
| Problem | Imbalanced binary classification |

Dataset: https://www.kaggle.com/competitions/ieee-fraud-detection/data

Dataset files are not distributed through this repository.

## Models

| Model | Purpose |
|---|---|
| XGBoost | Tabular benchmark |
| HGNN | Heterogeneous graph benchmark |
| AGAEP-HGNN | Adversarially trained graph model |

AGAEP stands for Attention-Guided Adaptive Edge Perturbation.

Model selection will consider predictive performance, robustness, calibration, explainability and computational efficiency.

## Planned System Architecture

```text
Transaction and Identity Data
             |
     Validation and Processing
             |
    Temporal Feature Engineering
             |
      +------+------+
      |             |
   XGBoost     Heterogeneous Graph
                    |
                  HGNN
                    |
               AGAEP-HGNN
      |             |
      +------+------+
             |
     Evaluation and Validation
             |
        Model Registry
             |
       Prediction API
             |
   Investigation Dashboard
             |
          Monitoring
```

## Technology Stack

| Component | Technology |
|---|---|
| Data processing | Polars, NumPy, PyArrow |
| Data validation | Pandera |
| Machine learning | XGBoost, Scikit-learn |
| Graph learning | PyTorch, PyTorch Geometric |
| Optimization | Optuna |
| Explainability | SHAP, graph explainers |
| MLOps | DVC, MLflow |
| Databases | PostgreSQL, Neo4j |
| API | FastAPI |
| Dashboard | Streamlit, Plotly, Pyvis |
| Monitoring | Evidently, custom metrics |
| Deployment | Docker, GitHub Actions |
| Development | uv, Pytest, Ruff |

## Project Documentation

| Document | Description |
|---|---|
| [Project Overview](docs/project_overview.md) | Objectives and development roadmap |
| [Technical Specification](docs/technical_specification.md) | Models and technical architecture |
| [Technical Decisions](docs/technical_decision.md) | Implementation decisions |
| [Model Validation Policy](docs/project_validation_policy.md) | Risk management and validation controls |

## Model Evaluation

The planned evaluation framework includes:

- Average Precision and ROC-AUC.
- Precision, recall, F1-score and false-positive rate.
- Probability calibration.
- Temporal backtesting.
- Controlled robustness experiments.
- Feature and graph explainability.
- Computational efficiency.
- Population and segment-level performance.

Accuracy is not the primary evaluation metric because the dataset is highly imbalanced.

## Model Risk Management

The project incorporates:

- Conceptual soundness assessment.
- Data and graph leakage prevention.
- Training stability and reproducibility.
- Model validation and stress testing.
- Explainability and segment analysis.
- Champion/challenger evaluation.
- Controlled model promotion.
- Drift detection and revalidation.

These are project-level technical controls and do not constitute regulatory certification.

## Development Setup

Prerequisites:

- Git.
- Python version compatible with pyproject.toml.
- uv package manager.

Install development dependencies:

```bash
uv sync --group dev
```

Run tests and code quality checks:

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

Additional setup instructions will be added as data processing, training and serving components are implemented.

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

[GitHub Actions CI](.github/workflows/ci.yml) runs on pull requests and pushes to `main` or `feature/**`. One Ubuntu AMD64 CPU job installs Python 3.11 and the locked development, ingestion, EDA and feature groups with uv cache reuse; it runs Ruff lint/format and all Pytest tests, including schema, leakage and synthetic DVC checks. The runner uses a writable temporary DVC site cache. No IEEE-CIS data, DVC remote, GPU or training dependency group is needed.

Run the same gates locally with `uv sync --locked --group ingestion --group eda --group feature-engineering`, `uv run --no-sync ruff check .`, `uv run --no-sync ruff format --check .` and `uv run --no-sync pytest -q`. Local macOS and CI Linux use the same lockfile but platform-specific wheels. Pytest prints test counts; line coverage reporting awaits an approved coverage dependency. Full-data DVC reproduction, model checks, security checks and deployment automation remain later increments.

## Development Roadmap

Phase 5A adds a CPU-only XGBoost environment and synthetic training interface. Install it with `uv sync --locked --group ingestion --group eda --group feature-engineering --group xgboost-cpu`; this excludes Torch, PyG and CUDA. The [training config](configs/models/xgboost.yaml) is provisional, and the [environment notebook](notebooks/modeling/01_xgboost_environment.ipynb) explains the synthetic smoke check. Phase 5B below provides the first full-data baseline; Phase 5D records the completed Optuna search. Local MLflow SQLite databases and artifacts must stay under ignored `models/` or another external directory.

Phase 5B reproduced the three affected train-only DVC feature stages: all 23 feature hashes and the training Parquet SHA-256 stayed unchanged. To rerun the fixed eight-feature baselines after the DVC stages are current, use `uv run --no-sync python -m fraud_detection.models.training` in the locked CPU and EDA environment. The run reads only chronological train and validation, then writes [ignored local models and MLflow evidence](models/) plus ROC, PR and learning curves. The [baseline notebook](notebooks/modeling/02_xgboost_baseline.ipynb) explains the actual results. Validation AP was 0.3771 unweighted and 0.3555 class-weighted; these are offline experimental results, with no threshold or champion selected.

Phase 5C compares the proposed ten-feature XGBoost matrix with those baselines and removes each historical feature in turn. With current DVC artifacts and local Phase 5B evidence, run `uv run --no-sync python -m fraud_detection.models.ablation`; results and MLflow artifacts stay under ignored `models/`. The [ablation notebook](notebooks/modeling/03_xgboost_feature_ablation.ipynb) reports validation AP 0.38966 for expanded unweighted and 0.35735 for expanded weighted. The train–validation gap remains open, and no feature or model is production approved.

Phase 5D adds approved Optuna 5 to the locked CPU group. After `uv sync --locked --group ingestion --group eda --group feature-engineering --group xgboost-cpu`, run `uv run --no-sync python -m fraud_detection.models.optimization` to resume the ignored SQLite study and MLflow parent run. The [optimization notebook](notebooks/modeling/04_xgboost_optimization.ipynb) explains three training-only temporal folds, the 30-trial search and actual results. The selected trial scored 0.38032 AP on original validation, below the Phase 5C expanded unweighted run; no production selection or threshold change occurred.

Phase 5E verifies the eight frozen XGBoost runs and artifact checksums without retraining. Run `uv run --no-sync python -m fraud_detection.models.comparative`; ignored comparison outputs feed the [Phase 5E notebook](notebooks/modeling/05_xgboost_comparative_evaluation.ipynb) and [comparison notes](docs/phase_5e_xgboost_comparison.md). The ten-feature unweighted model leads experimental validation AP at 0.38966; temporal diagnostics and all 15 model risks remain open.

Phase 5F adds three DVC stages for frozen validation features, fixed ten-feature CPU training and deterministic evaluation. Run `dvc repro xgboost_benchmark_evaluate` after locked CPU setup; the [Phase 5F guide](docs/phase_5f_xgboost_dvc.md) lists outputs, MLflow access and limitations. Reproduced validation AP is 0.38966; Phase 5 is complete as an offline benchmark, with all 15 model risks open.

The approved 18 phases and their scope are maintained in the [project overview](docs/project_overview.md). Engineering workflow and review triggers are in [AGENTS.md](AGENTS.md).

## Computational Strategy

Local development uses lightweight environments and small-scale model tests.

Computationally intensive graph training can run on compatible remote GPUs.

Training and inference dependencies are maintained separately to minimize deployment overhead and container image size.

## Current Status

Phase 3A/3B and Phase 4A–4F are implemented. Feature preparation remains experimental: serving availability, model training, validation and production approval are pending. See the [Phase 4 architecture](docs/phase_4a_preprocessing_architecture.md).

Implementation status, actual evaluation results and deployment instructions will be updated as each phase is completed.

No performance targets should be interpreted as achieved experimental results.

## Intended Use

This project is intended for educational, portfolio and experimental model development purposes.

It is not an independently validated financial institution fraud decisioning system.
