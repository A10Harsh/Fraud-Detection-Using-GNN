# Technical Decision Register

## 1. Purpose

Track important architectural, methodological and operational decisions throughout project development.

The register supports technical consistency, reproducibility and Model Risk Management without unnecessarily delaying implementation.

The previous academic project is a reference, not a restriction on technical improvements.

## 2. Decision Rules

- Preserve the finalized three-model scope.
- Prefer simple and maintainable solutions.
- Prevent data leakage and invalid evaluation.
- Support important model decisions with controlled experiments.
- Document assumptions, alternatives and limitations.
- Do not claim unsupported model performance.
- Avoid unnecessary dependencies and infrastructure.
- Never tune models using final test results.

## 3. Approval Requirements

| Decision category | Requirement |
|---|---|
| Routine engineering | Technical reasoning and tests |
| Library configuration | Compatibility and documented settings |
| Feature engineering | Leakage checks and comparative experiments |
| Model architecture | Technical justification and experimental evidence |
| Training configuration | Validation-based experiments |
| Material scope change | Project-owner approval |
| Validation thresholds | Justification and owner approval before final evaluation |
| Model promotion | Validation evidence and owner approval |

Routine implementation decisions do not require separate manual approval.

Changes affecting model families, evaluation integrity, major architecture or operational risk require explicit approval.

## 4. Decision Lifecycle

OPEN → PROPOSED → EVALUATED → APPROVED → IMPLEMENTED

Use REJECTED for unsuitable alternatives. Administrative and routine engineering decisions may be approved directly after the required checks. Model-related decisions require evidence appropriate to their impact.

## 5. Decision Register

### TD-00 — Project Roadmap

- Phase: 1.
- Decision: Adopt the 18-phase roadmap in project_overview.md.
- Requirement: Maintain consistent phase dependencies and documentation.
- Status: Approved project direction; verify repository alignment.
- Revised Phase 7/8 sequencing: Computational constraints postpone standalone full HGNN training until AGAEP-HGNN technical development is complete. Phase 7A–7E.2 technical gates are complete; 7E.3, 7E.4 and 7F are deferred, not completed. After AGAEP architecture and gradient controls are implemented, pretrain the shared discriminator under supervision, preserve an immutable baseline checkpoint and provenance before adversarial updates, then perform controlled adversarial training. Phase 9 compares the supervised and adversarial candidates under matched chronological controls. Earlier trial ranges are provisional and no model is selected.

### TD-01 — Dataset and Validation

- Phase: 2.
- Decision: Require the exact official CSV headers and typed columns. Reject duplicate transaction or identity IDs, invalid mandatory values, orphan identities and join cardinality changes. Report optional-column nulls as warnings without changing records.
- Decision: Left join identity to transactions. Normalize test identity `id-XX` names to train-style `id_XX` in Parquet, and add `identity_available`. Keep train labels and test data separate.
- Evidence: Synthetic validation tests and full-dataset DVC reproduction on 2026-12-15; 590,540 train and 506,691 test transaction rows preserved.
- Limitation: Identity category fields are retained as strings; later feature engineering must decide encodings. The join preserves source order for reproducible artifacts, but Phase 3 must still sort explicitly by `TransactionDT` and `TransactionID`.
- Status: Implemented for Phase 2. Continue monitoring source schema changes.

### TD-02 — Transaction Features

- Phase: 4.
- Finalize the initial six transaction features.
- Evaluate transformations, encoding and additional historical features.
- Evidence: Feature availability checks, leakage tests and controlled comparisons.
- Phase 4A-2 proposal: Keep training-fitted parameters separate from sequential historical state. Validate an illustrative six-scalar HGNN vector and compatible AGAEP-HGNN inputs; require strictly earlier raw offsets, batch-before-update ties, train-only typed vocabularies and separate missing/unseen handling. The vector and XGBoost candidates remain unapproved while scoring availability, semantics and policies are unresolved.
- Phase 4A-3 correction: Separate conditional offline experimental eligibility from production approval. Allow anonymized source columns in training-split experiments only under an explicit transaction-time availability assumption, train-only fitting, point-in-time history and graph controls. Exclude `TransactionID` and `isFraud`; use `TransactionDT` only as raw ordering context, never a direct input. The XGBoost, HGNN and AGAEP-HGNN configurations remain proposals; unknown semantics, serving availability and all 15 model risks remain open. No additional masked column is declared safe or unavailable without evidence.
- Phase 4B implementation: For conditional numerical experiments, normalize null/NaN/infinity before optional indicators and `log1p`; fit neural medians and one of standard or robust scaling on the manifest-matched training split only. XGBoost retains native missing numerical values and no scaling by default. Reject all-missing inputs unless zero fallback is explicit; use unit scale for zero variance/IQR. Keep graph categorical dimension and optional expanded indicators separate. Preserve outliers and all 15 open risks; measured distribution changes do not establish model improvement or production approval.
- Phase 4C implementation: Fit exact typed categories on training only, keep 0/1/2 for missing/unseen/rare, and use a configurable 20-row experimental rare threshold rather than EDA's 200-row descriptive support floor. Keep frequencies global and label-free, with a separate state sidecar; refit for temporal subfolds. XGBoost category codes require declared `c` type and a runtime compatibility smoke check before training. The graph sixth dimension remains `1[ProductCD=C]`, with a documented zero fallback and state sidecar, never a continuous category index. This provisional projection and all 15 model risks remain open.
- Phase 4D implementation: Use a provisional 10,000-raw-offset rolling window for conditional offline history; process equal-offset rows before updating typed `card1` and `card2` state. Compute label-free counts, recency, amount moments/ratio, first-seen and prior distinct DeviceType counts. Keep missing entities separate, retain `TransactionID` only for alignment, and preserve the existing model vectors. Window choice, serving availability, graph interpretation, comparative utility and all 15 model risks remain open; no feature gains production approval.
- Phase 4E implementation: Assemble frozen train-fitted numerical/category transforms with verified point-in-time history by `TransactionID`. Propose separate 8/10-feature XGBoost and 6/10-feature HGNN/AGAEP-HGNN variants without editing original vectors or approving features. The expanded graph DeviceType=mobile projection uses a proposed zero fallback with a distinct state sidecar while the earlier candidate remains blocked for production; historical missing entity counts use the same experimental fallback. Preserve XGBoost native numerical missing values, category type `c`, finite graph scalars and separate alignment IDs. Correlation screens are descriptive; all 15 model risks remain open.
- Phase 4F implementation: Version train-only fitted parameters, strictly prior history and model-specific matrices as three dependency-aware DVC stages after temporal splitting. Pin the lightweight NumPy/Polars feature group in `uv.lock`, cache deterministic artifacts without runtime fields, and share identical HGNN/AGAEP-HGNN matrix files through alias schemas. Phase 4F did not add a DVC remote, model training, production approval or change to the 15 open model risks.
- Phase 5A implementation: Keep 8/10-feature XGBoost proposals and category `c` metadata; add a CPU-only locked group with XGBoost and approved lightweight MLflow SQLite tracking dependencies. Use provisional `binary:logistic`/`hist`/CPU parameters, train-only class weighting, explicit validation-only early stopping, JSON model readback and hashed feature provenance. Synthetic smoke results do not approve features or close any of the 15 model risks.
- Phase 5B evidence: Reproduce only the three invalidated feature stages; all 23 feature artifact SHA-256 values and the training Parquet hash remained unchanged. Train two fixed eight-feature CPU baselines on 413,378 natural training rows, evaluate on 88,581 later natural validation rows, and use native AUCPR for early stopping while reporting scikit-learn AP separately. Unweighted validation AP was 0.3771; class-weighted AP was 0.3555. Weighting raised recall at threshold 0.5 from 0.2087 to 0.5861 but FPR from 0.00247 to 0.09435. These comparisons do not optimize thresholds, select a champion, approve features or close any of the 15 model risks.
- Phase 5 overfitting check: Six fixed-seed, unweighted eight-feature variants used the same chronological split and native AUCPR early stopping. Baseline train/validation scikit-learn AP was 0.58546/0.37710 (gap 0.20836). Changing only `colsample_bytree` from 1.0 to 0.8 gave 0.58563/0.38466 (gap 0.20098), with best iteration 295 and 15.03 s training. It is an offline challenger in `configs/models/xgboost_regularized.yaml`, not an approved replacement. `min_child_weight=5` alone gave validation AP 0.37414; `subsample=0.8` alone gave 0.36194. Combined `min_child_weight=5`, `subsample=0.8`, `colsample_bytree=0.8` gave 0.36500; raising child weight to 10 gave 0.37417; a further `eta=0.05`, `subsample=0.7` variant gave 0.36660. Narrower gaps mainly resulted from lower train AP and did not establish better generalization. The 0.00756 validation AP gain is exploratory, may reflect seed or temporal drift, and needs temporal-fold/repeated-seed confirmation before candidate selection. No internal test data, threshold tuning, production approval or model-risk closure was involved.
- Phase 5C evidence: Replayed train-only historical state into the later validation split and matched the two replayed training fields to the DVC artifact. With the unchanged Phase 5B protocol, the ten-feature unweighted model reached validation AP 0.38966, +0.01256 (+3.33%) over the eight-feature baseline, while its train–validation AP gap widened to 0.22931. Weighted expanded AP was 0.35735, +0.00190 over weighted baseline. Removing `txn_velocity_prior` reduced expanded unweighted AP by 0.00228; removing `card1_reuse_prior` reduced it by 0.00201. These same-period ablations are exploratory, do not establish causal importance or eliminate overfitting/temporal drift, and do not approve features, thresholds or a champion. All 15 model risks remain open.
- Phase 5D evidence: Three expanding training-only folds refitted numerical/category parameters and reused hash-verified strictly prior history. A seed-42 CPU Optuna TPE/median-pruner study attempted 30 trials (15 complete, 15 pruned, 0 failed) using mean fold AP; trial 16 led at 0.43783 ± 0.01402. The fixed median-best-round rule chose 500 rounds, with two folds at the cap. Frozen full-train refitting gave original validation AP 0.38032, below Phase 5C expanded unweighted AP 0.38966 despite a smaller AP gap (0.17223 versus 0.22931). Pilot resumption repeated three parameter sets, limiting distinct search coverage. No validation-driven retuning, threshold/calibration change, champion selection, production approval or closure of the 15 model risks occurred.
- Phase 5E evidence: Recomputed frozen predictions and fixed-0.5 metrics for eight retained XGBoost candidates on hash-matched chronological splits. Phase 5C expanded unweighted leads experimental validation AP at 0.38966; Phase 5D optimized scores 0.38032. Four complete-timestamp validation windows show declining AP and AP/prevalence lift for both; this is exploratory, not an independent test or Phase 11 stress test. All MLflow and local model hashes agree. Seed-42 sampler recreation repeated trial pairs (2,5), (3,6), (4,7), leaving 27 distinct sets; two selected-trial folds hit the 500-round cap. No new tuning, calibration, threshold choice, production champion or closure of the 15 open risks. See [Phase 5E comparison](phase_5e_xgboost_comparison.md).
- Phase 5F decision: Add three downstream DVC stages for leakage-controlled validation replay, fixed Phase 5C expanded-unweighted training and deterministic evaluation/manifests; keep run IDs, runtime and memory in ignored MLflow sidecars. The reproduced model hash and validation AP match Phase 5C. Future runs log Git status and actual dependency versions; historical Phase 5D omissions remain recorded, not backfilled. Phase 5E window AP/lift degradation strengthens the existing open population-drift/temporal-generalization risk, without proving its cause or closing any of the 15 risks. CPU CI checks imports and synthetic model/DVC contracts only. No production approval, champion, calibration or threshold change. See [Phase 5F DVC guide](phase_5f_xgboost_dvc.md).
- CI Stage 1 decision: Run one Linux AMD64 CPU GitHub Actions job for pull requests and `main`/`feature/**` pushes. Use Python 3.11, locked development/ingestion/EDA/feature dependencies and a uv cache; require Ruff and the full synthetic-compatible Pytest suite, including DVC reproduction checks with a writable temporary site cache. Defer coverage tooling, full-data reproduction, security gates, training and deployment to approved increments; all 15 model risks remain open.
- Status: OPEN.

### TD-03 — Graph Schema

- Phase 6A decision: Validate `txn` plus 14 typed entity namespaces and 28 directed relation triples against Phase 4 contracts and ingestion types; the prior report's 29-relation claim has no matching 15-node/14-entity schema. See [Phase 6A contract](phase_6a_graph_architecture.md).
- Entity policy: Fit independent sorted-token, zero-based vocabularies from training only; skip missing and unseen edges separately, preserving their distinct diagnostic states. This is a contract, not a fitted graph or production fallback.
- Temporal policy: Per-seed, strictly earlier raw-offset context at every message-passing hop; tied rows are batch-before-update. Exclude labels and direct time/ID inputs. No hub pruning or sampling threshold is selected.
- Phase 6C–6F decision/evidence: Share one [structural PyG topology](phase_6c_edge_assembly.md) across feature views. [Diagnostics](phase_6d_graph_analytics.md) expose extreme hubs; [temporal retrieval](phase_6e_temporal_validation.md) uses strict raw-offset cutoffs, independent seed views and batch replay. [Portable graph lineage](phase_6f_graph_pipeline.md) checksums existing arrays and reconstructs both PyG views without duplicate reverse edges; precise DVC dependencies avoid unnecessary upstream runs. These are structural controls. Layerwise model leakage, sampler policy and embeddings remain OPEN; all 15 model risks remain open.

### TD-04 — Temporal Splitting and Graph Availability

- Phases: 3, 4, 6, 7, 8, 11.
- Phase 3 decision: Use relative `TransactionDT` ordering and timestamp-group cuts nearest to the configured cumulative row proportions. Break equal-distance ties toward the earlier timestamp. Exclude labels from boundary selection.
- Evidence: Split manifest, synthetic integrity tests and full-data DVC reproduction. Phase 3 preserves all labelled rows and blocks duplicate IDs, time overlap, schema drift and class loss.
- Remaining: The [official IEEE-CIS data description](https://www.kaggle.com/competitions/ieee-fraud-detection/data) confirms a timedelta rather than an absolute timestamp, but its origin and unit remain undisclosed. Define label maturity, production feature cutoffs and graph availability before serving historical features or graph training.
- Status: Phase 3A temporal splitting is complete; later point-in-time decisions remain OPEN.
- Phase 3B decision: Run comprehensive profiling on the training split only, with visible notebook calculations and no mandatory DVC EDA stage. Notebook 09 uses validation only for predefined drift comparisons; internal and Kaggle test data remain excluded.
- Phase 3B evidence: All ten EDA notebooks are implemented and verified. Notebook 02's 12-flag missingness family checks chi-square expected counts, reports Cramér's V and applies Benjamini–Hochberg correction to testable flags. Inference remains exploratory because temporal and shared-entity dependence is unresolved.
- Phase 3B univariate decision: Use full-training numerical and categorical summaries, deterministic visualization samples, and IQR/MAD outlier rules as descriptive screens. Zero MAD is reported as undefined. No outlier treatment or feature selection is performed.
- Phase 3B bivariate decision: Use full-training class summaries, fixed descriptive amount bands, fraud prevalence and lift with a 200-row category support flag, and the existing outlier and missingness reports. Keep numerical comparisons and supported category lifts exploratory; temporal dependence, shared attributes and capture availability limit interpretation. Notebooks 05–06 complete the correlation and further hypothesis testing.
- Phase 3B multivariate decision: Screen a representative 36-feature numerical panel with deterministic 30,000-row pairwise correlation sampling and full-training feature–target coefficients. Record pairwise finite support and constant statuses. Use 0.70/0.90/0.95 absolute-correlation heuristics only to nominate later reduction experiments; rank/linear disagreements and missingness preclude automatic deletion.
- Phase 3B statistical decision: Keep numerical U and categorical Chi-square as separate BH families, preserve Notebook 02's missingness family, and skip invalid constant or sparse tests. Use asymptotic tie-adjusted U with U-derived Cliff's delta, uncorrected Cramér's V consistent with Notebook 02, and seeded natural-distribution sampled MI. Treat transaction-level p-values and high-cardinality MI as exploratory under shared-entity, temporal and capture-process dependence.
- Phase 3B temporal decision: Analyze `TransactionDT` in raw relative units because authoritative documentation does not specify its unit or origin. Use left-closed raw-time bins, count-weighted trailing prevalence and equal-duration training periods. Require strictly earlier timestamps for any future historical feature; treat equal-timestamp rows as one availability batch.
- Phase 3B entity decision: Keep the proposed 14 typed entity fields as separate namespaces and skip null edges. Treat full-training value degree, label composition and lift as retrospective EDA, never as direct historical or inference features. A preliminary 15-node-type/28-relation edge-count estimate and seeded small graph motivate Phase 6 relation and hub experiments, without finalizing the graph schema or claiming model superiority.
- Phase 3B drift decision: Reserve validation for predefined aggregate population checks. Fit PSI bins, categorical support groups, amount bands and typed entity vocabularies on training only. Read validation labels solely for aggregate prevalence. Report missingness, PSI, base-2 JS divergence, scaled Wasserstein and unseen context as descriptive monitoring candidates; no drift threshold drives feature selection or model choice.
- Phase 3B completion decision: Consolidate executed EDA reports without reopening transaction data. Phase 3A splitting and Phase 3B EDA/statistics complete the roadmap's Phase 3; Phase 4 is feature engineering and preprocessing. Keep the 11 Phase 4 feature ideas proposed, all 15 model risks open and ten readiness items pending. Require model-specific preprocessing contracts and later chronological ablation, point-in-time leakage tests, OOV handling and graph hub evaluation before adopting candidates. No EDA association or drift score establishes comparative model performance.

### TD-05 — HGNN Architecture

- Phase: 7.
- Phase 7B [experimental architecture](phase_7b_hgnn_architecture.md): two typed HeteroConv/SAGEConv layers, width-64 transaction projection and independent typed embeddings, mean neighbor and provisional mean active-relation aggregation, residual LayerNorm–ELU–dropout 0.2 blocks, and raw seed logits. Synthetic and bounded CPU passes verify tensor/gradient plumbing, not trained performance.
- Phase 7C [mini-batch validation](phase_7c_minibatch_and_leakage.md) preserves disjoint seed components and masks absent per-component relation outputs before the provisional mean. Synthetic and bounded real-graph fixed-weight logits agree within `atol=1e-6`, `rtol=1e-5`; this does not select batch size or establish training/serving safety. Activation, relation aggregation, initialization, entity-state policy, optimization and architecture comparisons remain OPEN.
- Evidence: Tensor tests, learning curves and architecture comparisons.
- Status: PROPOSED.

### TD-06 — AGAEP Generator

- Phase: 8.
- Phase 8A [proposal](phase_8a_agaep_architecture.md), after reviewing the uploaded report §§3.2–4.3: use present-forward-type attention and paired gates on existing historical edges; retain current associations, strict-prior eligibility and disconnected seed components. [Phase 8B](phase_8b_agaep_generator.md) implements provisional 64-wide ELU attention/edge-score MLPs with null context and neutral temperature 1.0. [Phase 8C](phase_8c_differentiable_perturbation.md) applies a per-seed hard cap to Bernoulli drops, restoring excess drops by lowest keep-probability rank before the same straight-through surrogate. This projection biases the draw; final budget and adversarial objectives remain unselected.
- Evaluate legal graph modifications in controlled offline experiments.
- Evidence: Context, attention, perturbation and graph integrity tests.
- Status: PROPOSED; bounded scoring/gating implemented, empirical validation OPEN.

### TD-07 — Adversarial Losses and Gradient Flow

- Phase: 8.
- Phase 8A specifies seed-only clean/adversarial objectives; the report's real/fake head remains unjustified. [Phase 8C](phase_8c_differentiable_perturbation.md) retains vanilla `SAGEConv` and adds weighted aggregation. [Phase 8D](phase_8d_adversarial_training.md) implements alternating negative perturbed loss for Generator and clean plus weighted perturbed loss for discriminator, with a provisional expected-budget penalty and hard cap. [Phase 8E–8G](phase_8eg_gpu_readiness.md) reuses the existing DVC bundle, frozen replay, E1 runner, MLflow and five-file transfer for guarded E1/E3/optional E4; bounded CPU handoff and recovery are observed. CUDA AGAEP behavior, numerical settings, full training, comparative value and all 15 model risks remain OPEN.
- Phase 9A [decision](phase_9a_local_inference.md): standalone Kaggle checkpoints cannot be weight-converted to PyG HGNN because message updates and typed entity indices differ; use a separate verified inference-only loader. [Phase 9B/9C](phase_9bc_comparative_evaluation.md) freezes three chronological validation subsets and E4's Platt/threshold, while XGBoost leads final AP. [Phase 9D](phase_9d_heldout_evaluation.md) applies that frozen choice to all held-out rows; ROC-AUC declines and FPR/review limits are breached. E4 is intended only, promotion and all 15 risks remain OPEN.
- Verify intended Generator gradients independently from auxiliary regularizers.
- Evidence: Gradient checks, numerical stability tests and ablation studies.
- Status: OPEN.

### TD-08 — Training and Sampling

- Phases: 7, 8, 9.
- Compare natural and balanced seed-node sampling.
- Phase 7A [bounded temporal sampler](phase_7a_temporal_sampling.md), 7B [HGNN architecture](phase_7b_hgnn_architecture.md), 7C [disconnected batches/leakage checks](phase_7c_minibatch_and_leakage.md), 7D [training pipeline](phase_7d_hgnn_training.md), 7E.1 [portable Kaggle preparation](phase_7e1_kaggle_preparation.md) and 7E.2 [bounded T4 CUDA/recovery/transfer verification](phase_7e2_cuda_verification.md) are technically complete. Phase 7E.3, 7E.4 and 7F remain deferred. The clean-commit transfer verifies permanent checkpoint recovery, not full-data performance. Preserve the supervised discriminator checkpoint as the HGNN baseline before adversarial updates. The [Phase 8B experiment plan](phase_8b_agaep_generator.md) retains E1, E3 and optional E4; E2/E5 are no longer standalone runs. Loss, seed policy, learning rate, batch size, fanout and model selection remain OPEN.
- Evaluate regularization, initialization and hyperparameter sensitivity.
- Evidence: Repeated-seed experiments and learning curves.
- Status: OPEN.

### TD-09 — Runtime and Resources

- Phases: 1, 7, 8, 14, 18.
- Define compatible Python, PyTorch, PyG and CUDA environments; Phase 7E.2 observed one Kaggle T4 with locked PyTorch 2.15.0+cu132, while future Kaggle image/device compatibility remains OPEN.
- Separate local development, remote training and serving dependencies.
- Evidence: Compatibility tests and CPU/GPU resource benchmarks.
- Status: OPEN.

### TD-10 — Evaluation Methodology

- Phases: 9, 11, 12.
- Define metric implementations, evaluation windows, uncertainty estimates and robustness protocols.
- Resolve threshold selection, clean/perturbed comparisons and explanation methodology.
- Evidence: Metric tests, backtesting and controlled ablations.
- Status: OPEN.

### TD-11 — XGBoost Benchmark

- Phases: 5, 9, 11.
- Implemented: Frozen 8/10-feature CPU experiments, train-only class weighting, temporal Optuna search and DVC/MLflow benchmark provenance; historical decisions remain in TD-02.
- Evidence: [Frozen comparison](phase_5e_xgboost_comparison.md) and [reproduction](phase_5f_xgboost_dvc.md).
- Remaining: Calibration, threshold selection, repeated-seed confirmation and production acceptance in later phases.
- Status: IMPLEMENTED for the offline Phase 5 benchmark; later acceptance remains OPEN.

### TD-12 — Unseen Entities and Inference

- Phases: 6, 7, 15, 17.
- Define unknown entity embeddings, vocabulary updates, graph scoring and fallback policies.
- Evaluate preprocessing parity and inference availability.
- Evidence: Historical replay, unseen entity tests and failure tests.
- Status: OPEN.

### TD-13 — Model Risk and Acceptance

- Phases: 10, 11, 12, 13, 17.
- Define calibration, fairness assessment, business cost assumptions and acceptance thresholds.
- Establish monitoring alerts, retraining and rollback criteria.
- Evidence: Validation results, risk assessments and documented approvals.
- Status: OPEN.

### TD-14 — MLOps and Deployment

- Phase 14A–14D decision: package only frozen E4 weights, transforms, typed vocabularies and unlabeled train/validation history in a checksummed deterministic ZIP. DVC packages and checks validation parity without executing held-out evaluation. MLflow uses explicit experimental model versions; choosing an earlier version is rollback, without a production alias.
- Stateful scoring requires complete tied-offset groups, strict-prior history updates and isolated seed components. Missing and unseen values remain distinct statuses without shared nodes. The original standalone architecture, Platt coefficients and 0.22193047404289246 threshold remain frozen.
- Phase 15 decision: [backend contracts](phase_15_backend.md) use a single PostgreSQL session-leased writer plus an in-process lock, atomic request/prediction/outbox commits, rollback journaling and verified restart replay. Complete tied groups must arrive together; late or separately submitted tied rows are rejected. Neo4j is an idempotent investigation projection and never an inference source. This deliberately defers distributed writers and production feature availability approval.
- Evidence and limits: [Phase 14 report](phase_14_mlops_inference.md) and [Phase 15 report](phase_15_backend.md). Operational hardening and production promotion remain OPEN. Held-out FPR/review constraints failed; all 15 model risks remain open.
- Phase 16 decision: [dashboard](phase_16_dashboard.md) uses FastAPI exclusively; Neo4j stores a separate label-free historical training projection with checksummed resumable imports. Bounded structural views and local connected groups are investigation aids, not model inputs or confirmed rings. Recorded predictions define review flags. The [portfolio browser review](application_gallery.md) found that PyVis group styling overrides supplied colors; the current color legend is unreliable and remains an open display limitation. Full import is manual and public demos must be synthetic. [Local startup](local_application.md) reuses existing services with a private literal environment file and a single supervised API/dashboard pair; it applies migrations but never imports or retrains. This remains Phase 15/16 maintenance, without deployment infrastructure.
- Phase 18 decision: [public portfolio evidence](portfolio_evidence.md) links reviewed aggregate figures and synthetic-only actual E4 captures without closing model/security risks; [closure review](phase_18_closure.md) records conditional PR readiness, unresolved OS vulnerabilities and unexecuted hosted/deployment gates; [serving optimization](phase_18_serving_optimization.md) uses per-request SQL bulk writes and bounded event-woken outbox delivery while preserving the ordered writer; [performance benchmarking](phase_18_benchmarking.md) separates HTTP scoring, ordered-writer rejections and asynchronous graph capacity; [runtime optimization](phase_18_runtime_optimization.md) removes offline-only API dependencies via lazy imports while retaining native historical import and full MLflow requirements; [serving containers](phase_18_containers.md) use a separate pinned CPU lock without changing training dependencies, external private bundles, isolated default Compose volumes and a distinct handwritten synthetic demo. CI reports unfixed HIGH risks and blocks all CRITICAL/fixable HIGH findings; publishing remains owner-enabled and environment-protected. CI gates digest-based publishing; manual protected deployment has application-image rollback, never automatic schema downgrade. Hosted and production governance remain OPEN.

### TD-15 — Pragmatic Engineering Governance

- Phase: Cross-cutting documentation; no application refactor approved here.
- Decision: Keep modular Python and tested notebook reuse; apply clean boundaries and domain terms only where they reduce coupling or ambiguity. Treat module/function size and complexity as review triggers, not mandatory splits.
- Rationale: Phase 4 contracts and validators have grown, while data, graph and deployment boundaries still need clarity. Preserve current behavior and risk gates; prioritize measured hotspots and regression-safe changes in their assigned phase.
- Status: IMPLEMENTED as development guidance. Candidate refactors remain proposals.

## 6. Decision Record Template

Use the following template for significant decisions:

```yaml
decision_id: TD-XX
title:
phase:
status: OPEN
problem:
alternatives:
proposed_approach:
acceptance_criteria:
evidence:
selected_approach:
justification:
limitations:
approval:
implementation_reference:
```

Use sub-identifiers such as TD-08.1 for independently evaluated choices.

Store detailed experiments in MLflow and link relevant artifacts instead of duplicating complete experimental reports.

## 7. Previous Project Reference

The previous academic report established an initial HGNN architecture and conceptual AGAEP framework.

Important gaps to resolve:

- Exact six-dimensional feature vector.
- Conflicting graph node/relation counts.
- Complete Generator architecture.
- Differentiable perturbation implementation.
- Exact adversarial loss equations.
- Temporal leakage prevention.
- Training and sampling configuration.
- Calibration and reproducible evaluation.

These gaps are development decisions, not barriers to reproducing an external research paper. Historical results must not be presented as newly achieved project performance.
## 8. Maintenance

Update this register only when a significant decision is proposed, evaluated or finalized.

Keep implementation details in code/configuration, experimental evidence in MLflow and validation requirements in [project_validation_policy.md](project_validation_policy.md).

Avoid duplicating architecture or roadmap information.
