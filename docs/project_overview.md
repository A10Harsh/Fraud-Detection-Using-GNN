# Graph-Based Financial Fraud Detection System

## 1. Project Overview

Develop a production-oriented financial fraud detection system using machine learning, heterogeneous graph neural networks and adversarial robustness.

The project extends a previous academic HGNN fraud detection project into a scalable, reproducible, explainable and deployment-ready system.

## 2. Objectives

- Detect fraudulent financial transactions.
- Identify suspicious relationships between transactions and shared entities.
- Address severe class imbalance.
- Improve robustness against structural graph perturbations.
- Prevent temporal and graph-based data leakage.
- Compare predictive performance against a strong tabular benchmark.
- Implement Model Risk Management and model governance controls.
- Build reproducible training, evaluation and deployment pipelines.
- Support real-time scoring and fraud investigation.
- Optimize computational resources and deployment costs.

## 3. Dataset

| Parameter | Details |
|---|---|
| Dataset | IEEE-CIS Fraud Detection |
| Transactions | Approximately 590,540 |
| Fraud prevalence | Approximately 3.5% |
| Input files | train_transaction.csv, train_identity.csv |
| Target | isFraud |
| Join key | TransactionID |
| Temporal field | TransactionDT |

Validate dataset dimensions and semantics during ingestion.

## 4. Model Scope

| Model | Purpose |
|---|---|
| XGBoost | Tabular benchmark |
| HGNN | Graph-based benchmark |
| AGAEP-HGNN | Adversarially trained graph model |

AGAEP stands for Attention-Guided Adaptive Edge Perturbation.

HGNN and AGAEP-HGNN share a comparable discriminator architecture to isolate the contribution of adversarial training.

The champion model is selected using validation evidence, not architectural preference.

## 5. System Architecture

```text
Raw Transaction and Identity Data
              |
      Ingestion and Validation
              |
        Temporal Splitting
              |
      EDA and Feature Engineering
              |
       +------+------+
       |             |
 Tabular Features   Graph Construction
       |             |
    XGBoost         HGNN
                     |
                 AGAEP-HGNN
       |             |
       +------+------+
              |
    Optimization and Calibration
              |
      Model Risk and Validation
              |
       Model Selection/Approval
              |
         Model Registry
              |
          FastAPI Service
              |
       Investigation Dashboard
              |
      Monitoring and Revalidation
```

DVC manages data and pipeline lineage. MLflow tracks experiments, artifacts and model versions.

## 6. Technology Stack

| Component | Technology |
|---|---|
| Language | Python |
| Environment management | uv |
| Data processing | Polars, NumPy, PyArrow |
| Data validation | Pandera |
| Statistical analysis | SciPy, Statsmodels |
| Visualization | Seaborn, Matplotlib, Plotly |
| Machine learning | Scikit-learn, XGBoost |
| Deep learning | PyTorch |
| Graph learning | PyTorch Geometric |
| Graph analytics | NetworkX |
| Hyperparameter optimization | Optuna |
| Explainability | SHAP, compatible PyG explainers |
| Data and pipeline versioning | DVC |
| Experiment tracking | MLflow |
| Relational database | PostgreSQL |
| Graph database | Neo4j |
| API | FastAPI, Pydantic |
| Database integration | SQLAlchemy |
| Dashboard | Streamlit, Plotly, Pyvis |
| Monitoring | Evidently, custom graph metrics |
| Testing | Pytest |
| Code quality | Ruff, pre-commit |
| Containerization | Docker, Docker Compose |
| CI/CD | GitHub Actions |
| Version control | Git, GitHub |

Pin compatible dependency versions. Avoid unnecessary infrastructure.

## 7. Development Roadmap

The approved 18 phases remain sequential. Phase 3A delivered chronological splitting; Phase 3B delivered ten EDA/statistical notebooks. Phase 4A–4F delivered conditional feature contracts, transforms, point-in-time history, proposed model matrices and reproducible DVC stages. A focused CI increment checks pull requests and branch pushes using synthetic data. Phase 5A established CPU XGBoost contracts; Phase 5B completed eight-feature chronological baselines; Phase 5C compared the ten-feature expansion and two historical feature ablations; Phase 5D completed training-only temporal Optuna optimization; Phase 5E consolidated eight frozen XGBoost candidates and four exploratory validation windows; Phase 5F versioned the fixed experimental benchmark with DVC and local MLflow provenance. Phase 6A defines [graph contracts](phase_6a_graph_architecture.md); Phase 6B builds [train-only nodes](phase_6b_node_construction.md); Phase 6C builds [structural edges](phase_6c_edge_assembly.md); Phase 6D reports [graph diagnostics](phase_6d_graph_analytics.md); Phase 6E adds [strict-prior retrieval](phase_6e_temporal_validation.md); Phase 6F adds [portable graph serialization and DVC lineage](phase_6f_graph_pipeline.md). Model-level graph leakage validation and training remain pending. No production features, thresholds or models are approved.

| Phase | Deliverable | Scope |
|---:|---|---|
| 1 | Project Initialization | Initialize repository and modular project structure; Configure uv, Ruff, Pytest and pre-commit; Initialize DVC, configuration management and logging; Define separate development, training and inference dependencies. |
| 2 | Data Ingestion and Validation | Ingest transaction and identity datasets using Polars; Validate schemas, identifiers, data types and join integrity; Generate data quality reports and Parquet artifacts; Integrate ingestion and validation with DVC. |
| 3 | Temporal Splitting, EDA and Statistics (3A splitting; 3B EDA/statistics) | Create chronological train-validation-test datasets; Perform comprehensive descriptive and inferential analysis; Evaluate missingness, imbalance, temporal patterns and entity distributions; Examine statistical significance, effect sizes and potential bias; Restrict exploratory analysis to development data. |
| 4 | Feature Engineering and Preprocessing | Implement leakage-controlled numerical and categorical transformations; Develop point-in-time velocity and historical entity features; Handle missing values, high cardinality and unknown categories; Version preprocessing artifacts and feature contracts. |
| 5 | XGBoost Benchmark | Train the tabular benchmark and run Optuna optimization on local Mac M2 CPU; compare class weighting and feature variants with chronological validation; track experiments using MLflow. The completed Phase 5D search attempted 30 trials; future search budgets require separate justification. |
| 6 | Heterogeneous Graph Construction | Build typed transaction and entity nodes; Construct forward and reverse relationships; Validate graph integrity and temporal availability; Perform graph statistics and connectivity analysis. |
| 7 | HGNN Development | [Bounded temporal sampling](phase_7a_temporal_sampling.md), an [experimental HGNN architecture](phase_7b_hgnn_architecture.md), [disconnected mini-batches](phase_7c_minibatch_and_leakage.md), an [experimental training pipeline](phase_7d_hgnn_training.md), [Kaggle preparation](phase_7e1_kaggle_preparation.md) and [bounded T4 CUDA verification](phase_7e2_cuda_verification.md) are implemented; later compare natural/balanced sampling and losses, assess stability and run approximately 3–5 targeted CUDA trials subject to benchmarking. |
| 8 | AGAEP-HGNN Development | Implement fraud context, EdgeTypeAttention and controlled perturbations; verify Generator gradients, pretraining and fine-tuning; reuse selected HGNN parameters with approximately 2–3 adversarial-specific CUDA trials, subject to benchmarking. |
| 9 | Comparative Evaluation and Candidate Selection | Compare tuned models on consistent periods; evaluate sensitivity and repeated-seed stability; calibrate probabilities, optimize thresholds and select candidate configurations before final testing. |
| 10 | Model Risk Assessment | Assess conceptual soundness and model assumptions; Identify data, methodological and implementation risks; Maintain a model risk register and mitigation controls. |
| 11 | Model Validation and Stress Testing | Evaluate discrimination, classification and calibration; Conduct temporal backtesting and robustness tests; Assess missing data, unseen entities and distribution shifts; Document limitations and uncertainty. |
| 12 | Explainability and Fairness Assessment | Apply SHAP to XGBoost; Apply compatible graph explainers and relation ablation; Assess explanation fidelity and stability; Evaluate performance across available transaction segments. |
| 13 | Model Governance | Apply predefined validation and acceptance gates; Select the champion and challenger models; Prepare model cards and validation reports; Require project-owner approval before promotion. |
| 14 | End-to-End MLOps Pipeline | Integrate DVC pipeline stages and MLflow tracking; Version models, datasets and preprocessing artifacts; Implement reproducibility, registration and rollback workflows. |
| 15 | Database and API Development | Configure PostgreSQL and Neo4j; Implement FastAPI prediction and investigation endpoints; Support single/batch scoring, validation and logging; Verify training-serving consistency and failure handling. |
| 16 | Investigation Dashboard | Build Streamlit monitoring and investigation interfaces; Visualize predictions, explanations and graph neighborhoods; Support risk-based transaction prioritization. |
| 17 | Model Monitoring | Monitor data, prediction and graph drift; Track delayed-label performance and calibration; Monitor unseen entities, latency and resource consumption; Define investigation, retraining and revalidation workflows. |
| 18 | Containerization and CI/CD | Build optimized training and inference containers; Configure Docker Compose and extend GitHub Actions beyond basic CI; Implement deployment and security checks; Complete deployment documentation and reproducibility verification. |

Cloud hosting is deferred until the complete local system is validated.

## 8. Development Workflow

- Work on one phase at a time.
- Create a dedicated feature branch for each phase.
- Complete implementation, tests and documentation before committing.
- Review phase results before merging into main.
- Do not begin dependent phases until prerequisites are complete.

## 9. Computational Strategy

Use macOS for local development, preprocessing and small-scale tests.

Use compatible remote GPU environments for full graph training.

Separate training, serving, database, dashboard and monitoring components. Exclude training datasets, notebooks and unnecessary CUDA dependencies from CPU inference images.

## 10. Success Criteria

- Reproducible and leakage-controlled data pipelines.
- Fair comparison of all three models.
- Validated adversarial training and gradient flow.
- Measurable predictive and operational performance.
- Documented model risk and explainability.
- Reliable API, dashboard and monitoring.
- Optimized containerized deployment.

Detailed acceptance criteria are in [project_validation_policy.md](project_validation_policy.md).

## 11. Documentation

- [technical_specification.md](technical_specification.md): Model architecture and technical requirements.
- [technical_decision.md](technical_decision.md): Open and approved implementation decisions.
- [project_validation_policy.md](project_validation_policy.md): Model risk, validation and acceptance controls.
- [AGENTS.md](../AGENTS.md): Development instructions.
- [README.md](../README.md): Repository introduction and usage.

The previous academic report is an architectural reference. Exact reproduction is not a project requirement.
