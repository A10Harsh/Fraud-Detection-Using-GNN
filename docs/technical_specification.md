# Technical Specification

## 1. Scope and development approach

Develop three models: XGBoost (tabular benchmark), HGNN (heterogeneous graph benchmark) and AGAEP-HGNN (adversarial graph model). The prior academic project provides an architectural starting point, not an exact-reproduction constraint. Controlled experiments and documented reasoning may improve it. Follow the hybrid Python/Jupyter approach in [AGENTS.md](../AGENTS.md): notebooks explain and explore; tested modules implement reusable logic.

## 2. Data preparation and features

Use IEEE-CIS transaction and identity data. Join on `TransactionID` while preserving transactions; validate schema, uniqueness, cardinality, missingness and target integrity. Store processed data as Parquet. Split train/validation/test chronologically, fit preprocessing on training only, calculate historical features point-in-time, and version data, splits and transformations with DVC. Verify `TransactionDT` semantics before calendar windows; do not reuse the prior project's split threshold of 180000.

The current **conditional offline proposal** has six scalar HGNN transaction inputs: `log1p(TransactionAmt)`, `identity_available`, robust-scaled `C1`, `D1` and `V13`, and the binary `ProductCD=C` indicator. This is not a claim about the prior project's exact six features or an approved production vector. For sampled transaction nodes: $X_{txn}\in\mathbb R^{N_{txn}\times6}$. Phase 4B implemented the five numerical components; Phase 4C implemented the provisional categorical indicator and an explicit missing/rare/unseen state sidecar. Evaluate transaction velocity, historical transaction frequency/amount statistics, entity reuse and historical graph statistics separately under strict point-in-time controls. Track initial and expanded dimensions separately; no direct cyclical time input is currently approved.

Entity nodes use learnable embeddings $E_t\in\mathbb R^{M_t\times d_t}$, where $M_t$ is vocabulary size and $d_t$ embedding dimension. Phase 4A–4C established source contracts and training-fitted numerical/categorical experimental transforms; their categorical indices are not graph indices. Phase 4D implemented offline historical state. Phase 6B fits [independent typed graph vocabularies](phase_6b_node_construction.md) on training only; Phase 7B adds [experimental typed embedding tables](phase_7b_hgnn_architecture.md). Production scoring availability, final feature selection and approval remain pending. See the [Phase 4 architecture](phase_4a_preprocessing_architecture.md) and [decision register](technical_decision.md).

## 3. Heterogeneous graph contract

Use PyTorch Geometric `HeteroData`. The [Phase 6A contract](phase_6a_graph_architecture.md) validates 15 proposed node types: `txn`; `card1`–`card6`; `addr1`, `addr2`; `p_email`, `r_email`; `device`, `devtype`; `os`, `browser`. Forward and reverse edges such as `("txn", "has_card1", "card1")` and `("card1", "rev_has_card1", "txn")` imply 28 directed relation types. [Phase 6C](phase_6c_edge_assembly.md) assembles this training structure with typed bounds, reverse correspondence and transaction-offset metadata. The complete graph is not a causal message-passing view. Do not invent a 29th relation to match the prior project's inconsistent count.

| Tensor/interface | Contract |
|---|---|
| Transaction features | $N_{txn}\times F$; initial $F=6$ |
| Entity embeddings | $N_{entity}\times d_{entity}$ |
| Relation `edge_index` | $2\times E_{relation}$ |
| Transaction labels | $N_{txn}$ |
| Heterogeneous inputs | `x_dict`, `edge_index_dict` |

Check node indices, duplicate edges and reverse-edge consistency; [Phase 6D diagnostics](phase_6d_graph_analytics.md) report training-only structure, [Phase 6E retrieval](phase_6e_temporal_validation.md) supplies seed-specific strict-prior neighborhoods, and [Phase 6F serialization](phase_6f_graph_pipeline.md) reconstructs portable CPU PyG views. [Phase 7B](phase_7b_hgnn_architecture.md) accepts seed-local feature-only views; [Phase 7C](phase_7c_minibatch_and_leakage.md) checks model-level seed isolation on synthetic and bounded training graph batches. Full-training behavior and production-time safety remain unresolved. Shared categories do not establish a person or fraud ring. Define unknown-entity and missing-context behavior.

## 4. XGBoost benchmark

Train the proposed eight- and ten-feature matrices on local Mac M2 CPU with `device=cpu`, `tree_method=hist` and binary logistic objective. Preserve native numerical missingness and `c` categorical metadata; validate schema, provenance and alignment before training. Compare unweighted and training-only class-weighted fits, then run controlled Optuna optimization during Phase 5 using chronological validation and MLflow. The completed Phase 5 protocol is frozen in configuration; its results remain experimental. Phase 9 calibrates probabilities, selects thresholds and compares candidates on consistent periods; document compute cost and feature-availability differences.

Phase 5B used only the eight-feature baseline with natural 413,378-row training and later 88,581-row validation splits. Both CPU runs used identical provisional parameters, native validation `aucpr` early stopping, best-iteration prediction and a fixed 0.5 reporting threshold. Scikit-learn AP is the primary reported metric and differs from XGBoost's native AUCPR. Validation AP was 0.3771 unweighted and 0.3555 class-weighted, against 0.03434 prevalence; class weighting raised fixed-threshold recall and false positives. These are offline results, not a selection or production approval. See the [baseline notebook](../notebooks/modeling/02_xgboost_baseline.ipynb).

Phase 5C reused that protocol and replayed strictly prior train-derived history into validation. Ten-feature validation AP was 0.38966 unweighted and 0.35735 weighted; removing velocity or card reuse from the unweighted model yielded 0.38738 or 0.38765. The unweighted expansion improved AP over the eight-feature baseline while widening the train–validation gap. See the [ablation notebook](../notebooks/modeling/03_xgboost_feature_ablation.ipynb); these offline comparisons do not authorize feature or model promotion.

Phase 5D used three complete-timestamp expanding folds within original training, with each fold's numerical and categorical fits isolated to its training prefix. Thirty sequential Optuna trials optimized mean fold AP; the selected trial reached 0.43783 ± 0.01402. A predeclared median fold-best rule fixed 500 rounds before original validation, where AP was 0.38032, below the Phase 5C expanded unweighted result. See the [optimization notebook](../notebooks/modeling/04_xgboost_optimization.ipynb). At Phase 5D completion, calibration/threshold choice remained pending; Phase 9 later froze the standalone candidate choices. Production acceptance remains open.

## 5. HGNN architecture

This section describes the **separate experimental PyG contract**. The served standalone E4 uses different explicit relation updates and typed indices; see the [actual E4 diagram](architecture.md#actual-standalone-e4-agaep-hgnn). Its weights cannot be transplanted into this architecture.

| Initial parameter | Value |
|---|---|
| Transaction input / projection | 6 or 10; Linear $F\to64$ |
| Hidden dimension / layers | 64; two graph convolutions |
| Operator / wrapper / within-relation aggregation | `SAGEConv`; `HeteroConv`; mean |
| Residual / normalization / dropout | Enabled; `LayerNorm`; 0.2 |
| Classification head | Linear $64\to1$ |

These are initial academic-project-based values, not fixed final hyperparameters. Project transaction features and entity embeddings, pass them through two heterogeneous convolution layers, then classify transaction representations. Two layers permit transaction→entity→transaction information exchange. Reference within-relation mean aggregation:

$$m_{v,r}=W_{r,root}h_v+W_{r,nbr}\frac{1}{|\mathcal N_r(v)|}\sum_{u\in\mathcal N_r(v)}h_u$$

Within-relation neighbor and cross-relation aggregations are distinct. The head computes $z_v=W_oh_v+b_o$ and $p_v=\sigma(z_v)$; return logits during training and probabilities at inference. Choose activation, relation aggregation, initialization, embedding sizes and layer ordering through documented technical decisions.

## 6. AGAEP-HGNN framework

The following proposal/implementation details belong to the PyG path. E4's archived standalone Generator has a different network; the portfolio diagram records its actual training and clean-serving boundary.

The [Phase 8A architecture and mathematics](phase_8a_agaep_architecture.md) specifies paired-edge perturbation, generator/discriminator objectives and training sequence. [Phase 8B](phase_8b_agaep_generator.md) implements continuous attention and eligible edge scores; [Phase 8C](phase_8c_differentiable_perturbation.md) implements bounded paired gates and weighted HGNN aggregation; [Phase 8D](phase_8d_adversarial_training.md) implements bounded alternating optimization with natural seeds, separate optimizers, checkpoint recovery and chronological clean validation. [Phase 8E–8G](phase_8eg_gpu_readiness.md) adds a checksummed shared remote bundle, E1/E3/optional E4 execution and MLflow transfer; full-data training remains opt-in. All checked-in training values remain experimental and unselected.

Attention-Guided Adaptive Edge Perturbation trains a comparable HGNN discriminator on original and controlled perturbed graphs. Components: Generator for structural perturbations; fraud-context encoder; relation-specific `EdgeTypeAttention`; valid perturbation mechanism; and fraud discriminator. Keep the Generator outside ordinary serving unless experiments justify it.

For nonempty available fraud-context set $F$, $c=\frac{1}{|F|}\sum_{i\in F}h_i$. Label release must precede the seed; without evidence use a learned null context, and never use validation or held-out labels as inputs. Phase 8A proposes attention normalized across the forward relation types **present in each seed view**, with reverse types tied to their corresponding forward type. Evaluate attention architecture and normalization; attention is not automatically causal importance.

Run controlled offline perturbations with documented candidate sets, probability functions, graph constraints, budgets, mask semantics and reverse-edge synchronization. Reference Bernoulli mask: $m_e\sim\operatorname{Bernoulli}(p_e)$. A straight-through surrogate is $\widetilde m=\operatorname{stopgrad}(m-p)+p$: the forward mask is discrete while its surrogate derivative with respect to $p$ is one. Boolean indexing of integer edge indices alone cannot carry a differentiable Generator-to-discriminator path. Standard `SAGEConv` has no direct edge-weight argument; Phase 8C provides a compatible weighted-mean path with identity and gradient checks. Phase 8D verifies bounded alternating updates; full adversarial training remains pending.

Confirm intended-objective gradients for Generator and attention parameters, gradient finiteness and parameter updates. Preserve differentiation through a frozen discriminator when required; monitor gradient norms and numerical stability. Define Generator and discriminator objectives before implementation, separating fraud classification from adversarial robustness. Do not add a real/fake head without a justified objective.

## 7. Losses and sampling

For binary target $y$ and predicted probability $p$, let $p_t=yp+(1-y)(1-p)$. Binary cross-entropy is $L_{BCE}=-\log(p_t)$; alpha-balanced Focal Loss is $L_{Focal}=-\alpha_t(1-p_t)^\gamma\log(p_t)$ with $\alpha_t=\alpha y+(1-\alpha)(1-y)$. Evaluate class weighting, $\alpha$, $\gamma$ and reduction strategy.

Use the [Phase 7A bounded temporal sampler](phase_7a_temporal_sampling.md) for seed-specific strictly prior graph views. [Phase 7C](phase_7c_minibatch_and_leakage.md) builds disconnected PyG batches and checks fixed-weight logit invariance; [Phase 7D](phase_7d_hgnn_training.md) adds seed-only training, frozen initial-feature validation replay and controlled training-mode isolation tests. [Phase 7E.1](phase_7e1_kaggle_preparation.md) adds full frozen initial/expanded validation artifacts and a portable remote bundle; [Phase 7E.2](phase_7e2_cuda_verification.md) verifies bounded T4 CUDA recovery and experiment transfer. These stages are technically complete; 7E.3, 7E.4 and 7F are deferred. Compare natural and balanced seed sampling and loss choices only in later controlled runs. Preserve natural validation/test distributions and global entity IDs for embedding lookup. PyG `NeighborLoader` integration remains an unresolved choice.

## 8. Training and optimization

XGBoost's Phase 5 experiments and the separate standalone Phase 9 comparison/frozen held-out evaluation are complete as experimental evidence. Full training/tuning of the PyG path remains deferred (7E.3/7E.4/7F). For that path, preserve supervised baseline weights before adversarial updates and use approved chronological budgets; no new settings are selected here. The evaluated standalone E4 is focal-trained, Platt-calibrated and frozen; its held-out FPR/review constraints failed. Monitor training stability in any later authorized experiment, without using held-out outcomes to tune it.

Continue MLflow provenance for bounded development runs; reserve Optuna and full-run comparisons for resumed compute stages with phase-specific budgets and chronological validation. Evaluate learning rate, optimizer, weight decay, hidden/embedding dimensions, dropout, Focal Loss parameters, batch size, neighbor fanout and justified AGAEP parameters. Assess sensitivity and repeated-seed stability. Never use final test data for optimization. Bounded CUDA verification does not select training settings or authorize full-data runs.

## 9. Evaluation and production

Compare discrimination, classification, calibration, business utility and computational efficiency. Core metrics include AP, ROC-AUC, precision, recall, F1, FPR, Brier score and ECE. Evaluate clean/perturbed graphs, sampling schemes and suitable ablations. Deferred Phase 12 calls for SHAP and compatible graph explainers/relation ablation; these are requirements, not implemented portfolio features. The [validation policy](project_validation_policy.md) controls statistical evidence, stress tests and provisional thresholds.

Version preprocessing, vocabularies, graph schemas and model artifacts. [Phase 15](phase_15_backend.md) wraps frozen Phase 14 E4 inference in FastAPI, PostgreSQL operational records and a Neo4j investigation projection. Score complete tied-offset groups under a single writer lease; persist requests, predictions and outbox entries atomically and replay committed history after restart. Reject late rows, labels and unavailable source fields. Preserve frozen calibration and threshold; synthetic availability declarations do not approve production features. [Phase 16](phase_16_dashboard.md) adds API-only Streamlit investigation pages and bounded structural graph views; historical initialization is a separate label-free import, and offline evaluation evidence never becomes live performance. Phase 17 drift monitoring remains deferred. Local Phase 18 latency/throughput/resource measurements and their limits are published in the [results guide](portfolio_results.md).

Separate development, training and inference dependencies; use compatible remote GPUs for full training when needed and keep serving independent of training-only infrastructure. DVC manages data lineage, MLflow tracks model evidence, Docker isolates services and CI/CD verifies changes. [Phase 18](phase_18_containers.md) separates CPU API/dashboard images, private read-only bundles, file secrets, project-scoped database volumes and explicit migration jobs. Synthetic demo mode is separately versioned and cannot represent E4 performance. See the [roadmap](project_overview.md) for phase timing and [technical decisions](technical_decision.md) for unresolved choices. Report actual experimental results apart from proposed targets.

## 10. Technical references

Verify pinned-version API compatibility against PyTorch/PyG, GraphSAGE and heterogeneous message-passing, Focal Loss, XGBoost, Optuna, DVC and MLflow documentation.
