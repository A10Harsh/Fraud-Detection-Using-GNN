# Graph-Based Financial Fraud Detection System

## 1. Project Overview

Develop a production-oriented financial fraud detection system using machine learning, heterogeneous graph neural networks and adversarial robustness.

The project extends an earlier academic HGNN project toward those engineering goals. The implemented application remains experimental: E4 is not production approved, its held-out operating limits failed, and all 15 model risks remain open. [Current portfolio and reading paths](index.md) distinguish delivered work from deferred validation, explainability and monitoring.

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

No champion is approved. Any future promotion must use validation evidence and the stated risk gates, not architectural preference. The standalone E1/E3/E4 checkpoints evaluated in Phase 9 are separate from the PyG training implementation.

## 5. System Architecture

![Implemented offline development, ordered E4 serving and recoverable investigation projection](assets/diagrams/system-architecture.svg)

See [five architecture diagrams](architecture.md) for the ML pipeline, actual standalone E4, inference sequence and Docker/CI/CD. PostgreSQL is authoritative; Neo4j is a separate investigation projection, never the inference graph store. Formal approval and monitoring are deferred, not hidden implementation stages.

DVC records pipeline lineage and MLflow tracks experiment/version evidence. Private prerequisites and stale DVC fingerprints are disclosed in the [evidence inventory](portfolio_evidence.md).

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
| Graph learning | Separate experimental PyG implementation; standalone E4 uses explicit PyTorch layers |
| Graph analytics | NetworkX |
| Hyperparameter optimization | Optuna |
| Explainability — deferred Phase 12 | Planned SHAP / compatible graph explainers; not implemented portfolio features |
| Data and pipeline versioning | DVC |
| Experiment tracking | MLflow |
| Relational database | PostgreSQL |
| Graph database | Neo4j |
| API | FastAPI, Pydantic |
| Database integration | SQLAlchemy |
| Dashboard | Streamlit, Plotly, Pyvis |
| Monitoring — deferred Phase 17 | Planned Evidently / graph drift controls; no completed monitoring service |
| Testing | Pytest |
| Code quality | Ruff, pre-commit |
| Containerization | Docker, Docker Compose |
| CI/CD | GitHub Actions |
| Version control | Git, GitHub |

Pin compatible dependency versions. Avoid unnecessary infrastructure.

## 7. Development Roadmap

The approved 18 phases remain the project structure. Phase 3A delivered chronological splitting; Phase 3B delivered ten EDA/statistical notebooks. Phase 4A–4F delivered conditional feature contracts, transforms, point-in-time history, proposed model matrices and reproducible DVC stages. A focused CI increment checks pull requests and branch pushes using synthetic data. Phase 5A established CPU XGBoost contracts; Phase 5B completed eight-feature chronological baselines; Phase 5C compared the ten-feature expansion and two historical feature ablations; Phase 5D completed training-only temporal Optuna optimization; Phase 5E consolidated eight frozen XGBoost candidates and four exploratory validation windows; Phase 5F versioned the fixed experimental benchmark with DVC and local MLflow provenance. Phase 6A defines [graph contracts](phase_6a_graph_architecture.md); Phase 6B builds [train-only nodes](phase_6b_node_construction.md); Phase 6C builds [structural edges](phase_6c_edge_assembly.md); Phase 6D reports [graph diagnostics](phase_6d_graph_analytics.md); Phase 6E adds [strict-prior retrieval](phase_6e_temporal_validation.md); Phase 6F adds [portable graph serialization and DVC lineage](phase_6f_graph_pipeline.md). Phase 7C checked model-level leakage on synthetic and bounded graph batches; full training and acceptance remain pending. No production features, thresholds or models are approved.

| Phase | Deliverable | Scope |
|---:|---|---|
| 1 | Project Initialization | Initialize repository and modular project structure; Configure uv, Ruff, Pytest and pre-commit; Initialize DVC, configuration management and logging; Define separate development, training and inference dependencies. |
| 2 | Data Ingestion and Validation | Ingest transaction and identity datasets using Polars; Validate schemas, identifiers, data types and join integrity; Generate data quality reports and Parquet artifacts; Integrate ingestion and validation with DVC. |
| 3 | Temporal Splitting, EDA and Statistics (3A splitting; 3B EDA/statistics) | Create chronological train-validation-test datasets; Perform comprehensive descriptive and inferential analysis; Evaluate missingness, imbalance, temporal patterns and entity distributions; Examine statistical significance, effect sizes and potential bias; Restrict exploratory analysis to development data. |
| 4 | Feature Engineering and Preprocessing | Implement leakage-controlled numerical and categorical transformations; Develop point-in-time velocity and historical entity features; Handle missing values, high cardinality and unknown categories; Version preprocessing artifacts and feature contracts. |
| 5 | XGBoost Benchmark | Train the tabular benchmark and run Optuna optimization on local Mac M2 CPU; compare class weighting and feature variants with chronological validation; track experiments using MLflow. The completed Phase 5D search attempted 30 trials; future search budgets require separate justification. |
| 6 | Heterogeneous Graph Construction | Build typed transaction and entity nodes; Construct forward and reverse relationships; Validate graph integrity and temporal availability; Perform graph statistics and connectivity analysis. |
| 7 | HGNN Development | Phase 7A–7E.2 technical work is complete: [bounded temporal sampling](phase_7a_temporal_sampling.md), [experimental architecture](phase_7b_hgnn_architecture.md), [disconnected mini-batches and leakage checks](phase_7c_minibatch_and_leakage.md), [training pipeline](phase_7d_hgnn_training.md), [Kaggle preparation](phase_7e1_kaggle_preparation.md) and [bounded T4 CUDA/transfer verification](phase_7e2_cuda_verification.md). Phase 7E.3, 7E.4 and 7F are deferred, not complete. Full training/tuning of this separate PyG implementation remain deferred; the evaluated E1 checkpoint is standalone. |
| 8 | AGAEP-HGNN Development | [Phase 8A–8G](phase_8eg_gpu_readiness.md) implements the separate PyG Generator, bounded differentiable perturbation, gradient/update checks, alternating training and guarded remote handoff. Later standalone Kaggle E1/E3/E4 checkpoints are verified/evaluated in Phase 9; their architecture is not weight-compatible with PyG. |
| 9 | Comparative Evaluation and Candidate Selection | [Phase 9B/C](phase_9bc_comparative_evaluation.md) compares four verified models using separate calibration/selection/final-validation periods. [Phase 9D](phase_9d_heldout_evaluation.md) executes frozen E4 held-out scoring; operating limits fail. E4 remains intended only; repeated-seed/stress evidence and promotion remain open. |
| 10 | Model Risk Assessment | Assess conceptual soundness and model assumptions; Identify data, methodological and implementation risks; Maintain a model risk register and mitigation controls. |
| 11 | Model Validation and Stress Testing | Evaluate discrimination, classification and calibration; Conduct temporal backtesting and robustness tests; Assess missing data, unseen entities and distribution shifts; Document limitations and uncertainty. |
| 12 | Explainability and Fairness Assessment | Apply SHAP to XGBoost; Apply compatible graph explainers and relation ablation; Assess explanation fidelity and stability; Evaluate performance across available transaction segments. |
| 13 | Model Governance | Apply predefined validation and acceptance gates; Select the champion and challenger models; Prepare model cards and validation reports; Require project-owner approval before promotion. |
| 14 | End-to-End MLOps Pipeline | [Phase 14A–14D](phase_14_mlops_inference.md) packages the frozen E4 candidate, verifies DVC lineage and validation parity, registers an experimental MLflow version, and provides stateful single/batch scoring. Production promotion remains blocked by governance and held-out operating-constraint failures. |
| 15 | Database and API Development | [Phase 15A–15E](phase_15_backend.md) implements the experimental FastAPI service, PostgreSQL authoritative events/predictions and recoverable Neo4j projection. One leased writer preserves chronological inference, tied groups, idempotency and restart replay. Production serving approval and distributed writers remain pending; Phase 18 adds gated delivery configuration, without remote execution evidence. |
| 16 | Investigation Dashboard | [Phase 16A–16F](phase_16_dashboard.md) adds five API-only Streamlit pages, bounded heterogeneous graph modes and an explicit resumable training-graph importer. Full historical import remains a manual operation; public demonstrations must use synthetic data. E4 remains experimental and unapproved. |
| 17 | Model Monitoring | Monitor data, prediction and graph drift; Track delayed-label performance and calibration; Monitor unseen entities, latency and resource consumption; Define investigation, retraining and revalidation workflows. |
| 18 | Containerization and CI/CD | [Phase 18](phase_18_containers.md) adds separate locked CPU serving images, isolated Compose services, synthetic/private modes, integration/build/security CI and gated GHCR/manual deployment configuration. Hosted publishing/deployment and production approval require owner-controlled evidence; training/GPU containers remain outside this serving increment. |

### Phase 7 status and deferred compute

| Subphase | Status | Evidence or remaining work |
|---|---|---|
| 7A, 7B, 7C, 7D | Technically complete | Temporal sampler, HGNN, isolated mini-batches/leakage checks and training pipeline; no full-data HGNN performance claim. |
| 7E.1, 7E.2 | Technically complete | Portable training preparation, bounded T4 CUDA recovery and verified experiment transfer. |
| 7E.3, 7E.4, 7F | Deferred, not completed | Resume after AGAEP-HGNN technical development; do not infer training, optimization or acceptance from bounded checks. |

Computational constraints motivate postponing standalone full HGNN training until AGAEP-HGNN development is complete. The shared supervised discriminator pretraining run will be checkpointed as the HGNN baseline **before** adversarial updates. Adversarial training then starts from that preserved checkpoint; Phase 9 compares both under consistent feature, temporal, sampling and evaluation controls. This scheduling decision does not approve a model or close any of the 15 open model risks.

Phase 8A has a validated proposal and executed synthetic notebook. [Phase 8B](phase_8b_agaep_generator.md) adds attention and candidate edge scores; [Phase 8C](phase_8c_differentiable_perturbation.md) adds paired budgeted gates and weighted HGNN aggregation; [Phase 8D](phase_8d_adversarial_training.md) adds bounded alternating optimization; [Phase 8E–8G](phase_8eg_gpu_readiness.md) verifies local E1/E3/E4 handoff, DVC lineage, MLflow transfer and guarded Kaggle readiness. E2/E5 are retired as standalone runs. Full training/setting selection for that PyG path remains deferred; later standalone checkpoint evidence is a separate contract, not its completion.

[Phase 9A](phase_9a_local_inference.md) records initial bounded standalone integration. Phase 9B/C subsequently verified the full 88,581-row validation replay before comparison; Phase 9D records the separately authorized held-out run. All 15 model risks remain open.

[Phase 9B/9C](phase_9bc_comparative_evaluation.md) compares four verified models on separate chronological calibration, selection and final-validation subsets. E4 is the intended candidate with frozen Platt calibration and threshold, but XGBoost leads final-period AP; model promotion remains gated by later evidence and approval.

[Phase 9D](phase_9d_heldout_evaluation.md) scored the 88,581 internal held-out rows with frozen E4 preprocessing, strict-prior graph replay, Platt calibration and threshold. AP was 0.26739; ROC-AUC fell to 0.76553 and the frozen FPR/review limits were breached. E4 remains unpromoted and all 15 model risks remain open.

Production cloud hosting is deferred until the complete system is validated; bounded remote GPU experiments are development evidence.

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

Start at the [documentation index](index.md), [application gallery](application_gallery.md) and [public results](portfolio_results.md). Phase reports retain their historical experiment scope.

- [technical_specification.md](technical_specification.md): Model architecture and technical requirements.
- [technical_decision.md](technical_decision.md): Open and approved implementation decisions.
- [project_validation_policy.md](project_validation_policy.md): Model risk, validation and acceptance controls.
- [AGENTS.md](../AGENTS.md): Development instructions.
- [README.md](../README.md): Repository introduction and usage.

The previous academic report is an architectural reference. Exact reproduction is not a project requirement.
