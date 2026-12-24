# Model Validation and Risk Management Policy

## 1. Purpose and principles

This project-level Model Risk Management policy applies to XGBoost, HGNN and AGAEP-HGNN throughout development, evaluation and deployment. It aims for reliable, reproducible, risk-aware behavior; it is neither regulatory certification nor independent institutional validation.

Prevent data and graph leakage; separate training, validation and final testing; evaluate on natural class distributions; assess assumptions, intended use, limitations, robustness, stability, explainability and operational efficiency. Define acceptance criteria before final testing and promote on evidence rather than complexity.

## 2. Data quality and leakage

Validate schemas, types, identifiers, missing/duplicate/invalid values, join and target integrity, outliers, numerical distributions, categorical cardinality and rare groups, temporal distributions, class prevalence, representation and selection bias. Critical integrity failures block dependent pipeline stages.

| Risk | Required control |
|---|---|
| Temporal leakage | Chronological train-validation-test split |
| Preprocessing leakage | Train-only fitting |
| Feature leakage | Point-in-time computation |
| Graph leakage | Seed-specific causal context at every message-passing hop; no same-time or future neighbor influence; time-available validation/test graphs |
| Label leakage | Labels only for authorized training/evaluation objectives |
| Evaluation leakage | No final-test model selection |
| Threshold leakage | Select thresholds on validation data |

Automate split-integrity and leakage tests.

Conditional offline feature eligibility permits controlled training-split experiments, not production use. Production approval requires demonstrated scoring-time availability, leakage evidence and the documented owner decision. Refit global encoders within each chronological training fold; never treat full-training category frequency as a point-in-time historical feature. Preserve typed missing, rare and unseen states and test serving parity before deployment. See [Phase 4 architecture](phase_4a_preprocessing_architecture.md) for the implemented experimental interfaces.

## 3. Class imbalance and conceptual soundness

Profile fraud prevalence by temporal period and segment; compare natural and balanced seed-node training, class weighting and Focal Loss without excessive combined weighting. Preserve natural validation/test distributions and reassess calibration after imbalance-related training changes. Accuracy is supplementary, never the primary selection metric.

Assess business objective and model suitability; feature relevance and availability; statistical assumptions; graph schema and message passing; adversarial objectives and gradients; loss suitability; complexity against incremental benefit; and operational/population limits. Document the rationale for each model and major modeling decision.

## 4. Training stability

Monitor training/validation loss, learning curves, generalization gaps, under/overfitting, initialization, activations, exploding/vanishing gradients, non-finite losses/gradients, adversarial stability, hyperparameter sensitivity and repeated-seed reproducibility. Use regularization, early stopping or gradient clipping when justified. Actual gradients and parameter updates must verify Generator learning.

## 5. Performance metrics

| Metric | Purpose |
|---|---|
| Average Precision (AP) | Primary imbalanced classification metric |
| ROC-AUC | Discrimination |
| Precision; recall; F1-score | Alert reliability; detection coverage; balance |
| False positive rate; recall at fixed FPR | Legitimate impact; constrained detection |
| Brier score; Expected Calibration Error (ECE) | Probability accuracy; calibration |
| Precision@K; Recall@K | Review queue quality; detection within capacity |
| Fraud amount capture | Financial fraud coverage |

Report accuracy as supplementary. Distinguish AP from trapezoidal PR-AUC. Report threshold-dependent metrics at the same selected operating threshold unless explicitly labeled otherwise.

## 6. Provisional acceptance targets

These engineering targets are proposed, not achieved results or regulatory requirements.

| Metric | Proposed target |
|---|---:|
| ROC-AUC | ≥ 0.85 |
| Average Precision | ≥ 0.40 |
| Precision | ≥ 0.50 |
| Recall | ≥ 0.60 |
| F1-score | ≥ 0.55 |
| False positive rate | ≤ 3% |
| Recall at 1% FPR | ≥ 40% |

Assess feasibility during development and obtain approval before freezing final targets. Never revise targets after seeing final-test results; document any failure.

## 7. Generalization and statistical stability

| Control | Provisional target |
|---|---|
| Train-validation ROC-AUC gap | ≤ 0.05 |
| ROC-AUC standard deviation across seeds | ≤ 0.02 |
| ECE | ≤ 0.05 |
| Brier score | Better than prevalence-only prediction |
| Relative AP degradation under predefined stress | ≤ 15% |
| Critical leakage findings | Zero |

Evaluate multiple temporal windows and random seeds. Define procedures and sample requirements before testing; use confidence intervals that account for temporal/entity dependence where feasible.

## 8. Adversarial robustness

Evaluate HGNN and AGAEP-HGNN under comparable controlled offline graph perturbations. Required experiments: clean and perturbed graph evaluation; Generator gradient verification; attention and adversarial-training ablations; missing-relationship and unseen-entity stress tests.

| Proposed AGAEP requirement | Target |
|---|---|
| Clean AP degradation versus HGNN | ≤ 2% relative |
| Perturbed AP improvement versus HGNN | ≥ 10% relative |
| Graph integrity violations | Zero |
| Required gradient checks | Pass |

Define perturbation constraints, evaluation conditions and severity before testing. These targets do not guarantee robustness to unknown real-world threats.

## 9. Calibration and threshold selection

Evaluate reliability diagrams, Brier score and ECE. Compare suitable calibration methods on held-out development data. Select thresholds using detection coverage, false-positive limits, investigation capacity, estimated fraud losses and review costs. Document cost assumptions; synthetic business assumptions are not institutional outcomes. Freeze calibration and thresholds before final evaluation.

## 10. Bias and fairness assessment

Evaluate precision, recall, FPR, calibration and support across transaction-amount bands, product and device categories, missing-identity groups, entity-frequency groups, known/unseen entities and temporal periods. Investigate material disparities and possible causes. Do not infer protected demographics from anonymous features or claim comprehensive protected-group fairness certification from this dataset.

## 11. Explainability

| Model | Approach |
|---|---|
| XGBoost | SHAP and feature-level analysis |
| HGNN | Compatible graph explainers and relation ablation |
| AGAEP-HGNN | Graph explanations and robustness analysis |

Assess explanation fidelity, stability, consistency and limits. Attention weights are not automatically causal explanations; shared graph relationships are not confirmed fraud rings.

## 12. Stress and operational validation

Test increased missingness; unseen cards, devices and email domains; temporal and transaction-amount shifts; graph sparsity and missing relations; changed fraud prevalence; invalid/incomplete requests; resource limits and service failures. Version configurations and record baselines, degradation, severity and mitigation.

Measure training duration and peak CPU/GPU memory; model size and loading time; single/batch P50/P95/P99 inference latency; throughput; graph retrieval overhead; image size; CPU/memory use; and estimated infrastructure cost. Benchmark intended hardware before setting operational acceptance limits. Validate preprocessing parity, entity mappings, versioning and fallback behavior.

## 13. Monitoring

| Category | Requirement |
|---|---|
| Data quality | Schema failures, missingness, invalid inputs |
| Data drift | Numerical/categorical distribution change |
| Graph drift | Degree, connectivity, entity frequency |
| Prediction drift | Probability distribution and alert rate |
| Performance | AP, precision, recall, FPR after labels mature |
| Calibration | Brier score and ECE after labels mature |
| Operational | Latency, throughput, errors, resources |

Use Evidently where suitable and custom graph metrics. Phase 5E found declining AP and AP/prevalence lift across four chronological validation windows, adding model-performance evidence to the open temporal-generalization risk; the slices are exploratory, not independent stress tests. Unsupervised drift alone is not evidence of performance degradation. Set warning/critical thresholds using development evidence.

## 14. Governance, promotion and rollback

Maintain model inventory/version history, development documentation, conceptual soundness assessment, risk register, validation reports/model cards, champion/challenger comparison, known limitations/intended use, and approval/rollback records. Classify findings as critical, high, medium or low. Unresolved critical risks block promotion; high risks require mitigation or explicit acceptance.

Promotion requires reproducible candidate artifacts; completed validation and stress testing; frozen thresholds/calibration; reviewed risks; operational/integration tests; documented champion selection; and project-owner approval. Never automatically promote AGAEP-HGNN. If no candidate meets the gates, retain an approved model or block initial promotion.

Investigate sustained drift, material degradation, schema changes and operational failures. Retrain from versioned data and repeat validation gates before promotion. Keep prior approved artifacts and compatible rollback procedures; record triggers, outcomes and deployment decisions.

## 15. Validation evidence

Use DVC for data lineage and MLflow for configurations, metrics, predictions, plots and validation artifacts. Retain test results and model decisions in reproducible records. Project-owner approval does not constitute independent institutional validation.
