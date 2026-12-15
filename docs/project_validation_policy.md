# Model Validation and Risk Management Policy

## 1. Purpose

Define validation requirements for XGBoost, HGNN and AGAEP-HGNN throughout development, evaluation and deployment.

The objective is to establish reliable, reproducible and risk-aware model behavior.

This policy represents project-level Model Risk Management controls, not regulatory certification or independent institutional validation.

## 2. Validation Principles

- Prevent data and graph leakage.
- Maintain separation between training, validation and final testing.
- Evaluate predictive performance under natural class distributions.
- Assess model assumptions, limitations and intended use.
- Measure robustness, stability, explainability and operational efficiency.
- Define acceptance criteria before final testing.
- Promote models based on evidence, not complexity.

## 3. Data Quality Validation

Validate:

- Schema, data types and identifiers.
- Missing values, duplicates and invalid values.
- Join integrity and target consistency.
- Outliers and numerical distributions.
- Categorical cardinality and rare categories.
- Temporal distributions and class prevalence.
- Population representativeness and selection bias.

Critical data integrity failures must block dependent pipeline stages.

## 4. Leakage Prevention

| Risk | Required control |
|---|---|
| Temporal leakage | Chronological train-validation-test splitting |
| Preprocessing leakage | Fit transformations on training data only |
| Feature leakage | Point-in-time feature computation |
| Graph leakage | Prevent future nodes/edges influencing historical predictions |
| Label leakage | Restrict labels to authorized training/evaluation objectives |
| Evaluation leakage | Exclude final test data from model selection |
| Threshold leakage | Select thresholds using validation data |

Implement automated leakage and split integrity tests.

Validation and test graphs must respect transaction-time information availability.

## 5. Class Imbalance

- Profile fraud prevalence by temporal period and segment.
- Compare natural and balanced seed-node training.
- Evaluate class weighting and Focal Loss.
- Avoid excessive combined weighting.
- Preserve natural validation and test distributions.
- Assess calibration after imbalance-related training changes.

Accuracy must not be the primary model selection metric.

## 6. Conceptual Soundness

Assess:

- Business objective and model suitability.
- Feature relevance and availability.
- Statistical assumptions and limitations.
- Graph schema and message-passing logic.
- Adversarial objectives and gradient mechanisms.
- Loss function suitability.
- Model complexity versus incremental benefit.
- Expected operational and population limitations.

Document why each model and major modeling decision is appropriate.

## 7. Training Stability

Monitor:

- Training and validation loss.
- Learning curves and generalization gaps.
- Underfitting and overfitting.
- Initialization and activation behavior.
- Exploding and vanishing gradients.
- Non-finite losses and gradients.
- Adversarial optimization stability.
- Hyperparameter sensitivity.
- Repeated-seed reproducibility.

Use appropriate regularization, early stopping and gradient clipping when justified.

Generator learning must be supported by actual gradient and parameter-update evidence.

## 8. Performance Metrics

| Metric | Purpose |
|---|---|
| Average Precision | Primary imbalanced classification metric |
| ROC-AUC | Discrimination ability |
| Precision | Fraud alert reliability |
| Recall | Fraud detection coverage |
| F1-score | Precision-recall balance |
| False positive rate | Legitimate transaction impact |
| Recall at fixed FPR | Detection under false-positive constraints |
| Brier score | Probability accuracy |
| ECE | Calibration error |
| Precision@K | Investigation queue quality |
| Recall@K | Detection within review capacity |
| Fraud amount capture | Financial fraud coverage |

Report accuracy as a supplementary metric.

Distinguish Average Precision from trapezoidal PR-AUC.

Report threshold-dependent metrics at the same selected operating threshold unless explicitly labeled otherwise.

## 9. Provisional Acceptance Targets

These are engineering targets, not achieved results or regulatory requirements.

| Metric | Proposed target |
|---|---:|
| ROC-AUC | ≥ 0.85 |
| Average Precision | ≥ 0.40 |
| Precision | ≥ 0.50 |
| Recall | ≥ 0.60 |
| F1-score | ≥ 0.55 |
| False positive rate | ≤ 3% |
| Recall at 1% FPR | ≥ 40% |

Assess feasibility during development and obtain approval before freezing final targets.

Do not modify targets after inspecting final test results.

Failure to meet a target must be documented rather than concealed.

## 10. Generalization and Statistical Stability

| Control | Provisional target |
|---|---|
| Train-validation ROC-AUC gap | ≤ 0.05 |
| ROC-AUC standard deviation across seeds | ≤ 0.02 |
| Expected Calibration Error | ≤ 0.05 |
| Brier score | Better than prevalence-only prediction |
| Relative AP degradation under predefined stress | ≤ 15% |
| Critical leakage findings | Zero |

Evaluate multiple temporal windows and random seeds.

Use suitable confidence intervals that account for temporal and entity dependence where feasible.

Define evaluation procedures and sample requirements before testing.

## 11. Adversarial Robustness

Evaluate HGNN and AGAEP-HGNN under comparable controlled offline graph perturbation conditions.

### Required Experiments

- Clean graph evaluation.
- Controlled perturbed graph evaluation.
- Generator gradient verification.
- Attention contribution ablation.
- Adversarial training contribution ablation.
- Missing relationship and unseen entity stress tests.

### Proposed AGAEP Targets

| Requirement | Target |
|---|---|
| Clean AP degradation versus HGNN | ≤ 2% relative |
| Perturbed AP improvement versus HGNN | ≥ 10% relative |
| Graph integrity violations | Zero |
| Required gradient checks | Pass |

Define perturbation constraints, evaluation conditions and severity before testing.

These targets do not guarantee robustness against unknown real-world threats.

## 12. Calibration and Threshold Selection

Evaluate reliability diagrams, Brier score and ECE.

Compare suitable calibration methods using held-out development data.

Select classification thresholds using:

- Fraud detection coverage.
- False-positive constraints.
- Investigation capacity.
- Estimated fraud losses.
- Estimated review costs.

Document cost assumptions. Do not present synthetic business assumptions as actual institutional financial outcomes.

Freeze calibration and threshold configuration before final evaluation.

## 13. Bias and Fairness Assessment

Evaluate performance across available segments, including:

- Transaction amount bands.
- Product categories.
- Device categories.
- Missing identity groups.
- Entity frequency groups.
- Known and unseen entities.
- Temporal periods.

Assess precision, recall, false-positive rate, calibration and sample support.

Investigate material disparities and their possible causes.

Do not infer protected demographic attributes from anonymous transaction features.

The dataset does not support comprehensive protected-group fairness certification.

## 14. Explainability

| Model | Approach |
|---|---|
| XGBoost | SHAP and feature-level analysis |
| HGNN | Compatible graph explainers and relation ablation |
| AGAEP-HGNN | Graph explanations and robustness analysis |

Evaluate explanation fidelity, stability, consistency and limitations.

Do not treat attention weights as automatically causal explanations.

Distinguish suspicious graph relationships from confirmed coordinated fraud rings.

## 15. Stress Testing

Evaluate controlled scenarios involving:

- Increased missingness.
- Unseen cards, devices and email domains.
- Temporal distribution changes.
- Transaction amount shifts.
- Graph sparsity and missing relationships.
- Changed fraud prevalence.
- Invalid or incomplete inference requests.
- Resource limitations and service failures.

Record baseline performance, degradation, severity and mitigation.

Keep stress-test configurations versioned and reproducible.

## 16. Operational Validation

Measure:

- Training duration and peak CPU/GPU memory.
- Model size and artifact loading time.
- Single and batch inference latency.
- P50, P95 and P99 latency.
- Prediction throughput.
- Graph retrieval overhead.
- Container image size.
- CPU and memory consumption.
- Estimated infrastructure cost.

Set operational acceptance limits after benchmarking the intended hardware.

Validate preprocessing parity, entity mapping, model versioning and fallback behavior.

## 17. Monitoring

| Category | Monitoring requirement |
|---|---|
| Data quality | Schema failures, missingness, invalid inputs |
| Data drift | Numerical and categorical distribution changes |
| Graph drift | Degree, connectivity and entity frequency changes |
| Prediction drift | Fraud probability distribution and alert rate |
| Performance | AP, precision, recall and FPR after labels mature |
| Calibration | Brier score and ECE after labels mature |
| Operational | Latency, throughput, errors and resources |

Use Evidently where suitable and custom metrics for graph-specific monitoring.

Do not treat unsupervised drift signals as proof of model performance degradation.

Define warning and critical thresholds using development evidence.

## 18. Model Governance

Maintain:

- Model inventory and version history.
- Model development documentation.
- Conceptual soundness assessment.
- Model risk register.
- Validation reports and model cards.
- Champion/challenger comparison.
- Known limitations and intended use.
- Approval and rollback records.

Classify findings as critical, high, medium or low.

Unresolved critical risks must block model promotion.

High-risk findings require mitigation or explicit risk acceptance before promotion.

## 19. Model Promotion

Promotion requires:

1. Reproducible candidate artifacts.
2. Completed validation and stress testing.
3. Frozen thresholds and calibration.
4. Reviewed risk findings.
5. Operational and integration tests.
6. Documented champion selection.
7. Project-owner approval.

Do not automatically promote AGAEP-HGNN.

If no candidate meets the required gates, retain the existing approved model or block initial promotion.

## 20. Retraining and Rollback

Investigate sustained drift, material performance degradation, schema changes and operational failures.

Retraining must use versioned data and undergo the required validation gates before promotion.

Maintain previous approved artifacts and compatible rollback procedures.

Record retraining triggers, evaluation outcomes and deployment decisions.

## 21. Validation Evidence

Use DVC for data lineage and MLflow for model configurations, metrics, predictions, plots and validation artifacts.

Retain test results and model decisions in reproducible records.

Project-owner approval is not equivalent to independent institutional validation.