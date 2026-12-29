# Phase 4A-2: proposed preprocessing architecture

This document preserves the Phase 4A design and subsequent Phase 4B–4F implementation evidence. Current progress is maintained in the [roadmap](project_overview.md#7-development-roadmap); graph and production approval decisions remain open.

## Scope and inputs

This phase defines schema-validated **plans**, not fitted transformations or final feature selection. It reads the Phase 4A-1 [feature contract](../configs/features/feature_contract.yaml), its local-only training inventory (`artifacts/feature_engineering/feature_inventory.parquet`, not distributed), training Parquet and split manifest for hash verification, and existing [EDA reports](phase_3b_eda.md). Validation, internal test, Kaggle test, raw and merged transactions are outside the architecture review. The [model validation policy](project_validation_policy.md) remains the later acceptance gate.

[`preprocessing.yaml`](../configs/features/preprocessing.yaml) is versioned and marked `proposed`. `preprocessing.py` validates candidate definitions, model vectors, train-only fitting scope and separate artifact metadata; `availability.py` validates strictly prior raw offsets, tied batches and entity policies. The executed [notebook](../notebooks/feature_engineering/01_feature_contracts.ipynb) explains the Phase 4A-2 choices with actual inventory counts. Phase 4A-3 adds conditional offline eligibility: 432 columns can be considered for training-split experiments, one is temporal context only, and two are excluded. No feature is production approved: 434 source columns have unknown prediction-time availability and 417 have uncertain semantics.

## Boundaries and reusable interfaces

| Interface | Contract |
|---|---|
| Fit guard | Only the manifest-matched training split may supply fitted parameters. |
| Numerical candidate | Named source, scalar formula, training-fitted parameters, missing policy and justification. |
| Categorical candidate | Nominal source, explicit category rule and separate missing/unknown policy candidate. |
| Historical candidate | Named source and strictly earlier raw `TransactionDT` rule; sequential state is separate. |
| Model proposal | Ordered candidates validated against source roles, applicability and output dimensions. |
| Artifact manifest | JSON schema, training/config/contract hashes and kind-specific scope; no fitted values here. |

Fitted preprocessing parameters are static after training fit. Historical state advances sequentially and must have a different artifact kind, metadata and lifecycle. The serializer validates manifests for `fitted_parameters` versus `historical_state`; it does not serialize parameter values or implement state updates. A candidate formula is documentation, not executable code.

## Proposed model configurations

XGBoost proposes five numerical candidates (`TransactionAmt`, `C1`, `D1`, `V13`, `identity_available`), three nominal candidates (`ProductCD`, `card1`, `DeviceType`) and two historical candidates (prior transaction velocity, prior typed-card reuse). These ten are a focused offline configuration from the conditional pool, not all 432 columns. Raw tree inputs and transformed neural inputs are separate proposals. Categorical encoding and train-fitted missing handling remain undefined and need chronological comparison.

The **new proposed** initial HGNN transaction vector has six scalar dimensions. It is not asserted to reproduce the academic project's exact six features:

| Dimension | Candidate formula | Missing/unknown policy candidate | Reason for review |
|---:|---|---|---|
| 1 | $\log(1+\mathrm{TransactionAmt})$, after nonnegative check | Reject unexpected missing | Amount skew 17.64 in Notebook 03; compare raw amount. |
| 2 | $1[\mathrm{identity\_available}]$ | Reject unexpected missing | Capture availability changed across periods. |
| 3 | $(C1-\mathrm{median}_{train})/\mathrm{IQR}_{train}$ | Train median; zero-IQR unresolved | C1 tail/mean shift despite low PSI. |
| 4 | $(D1-\mathrm{median}_{train})/\mathrm{IQR}_{train}$ | Train median; zero-IQR unresolved | D1 distribution shift; masked meaning. |
| 5 | $(V13-\mathrm{median}_{train})/\mathrm{IQR}_{train}$ | Train median; zero-IQR unresolved | Representative masked V field; drift review. |
| 6 | $1[\mathrm{ProductCD}=C]$ for known products | Phase 4C zero fallback with state sidecar; provisional | Supported product segment; nominal code, no numeric ordering. |

All medians, IQRs and category support are fitted on training only. A scalar category indicator cannot express a separate unknown state; Phase 4C defines an explicit binary projection plus state sidecar, still subject to chronological evaluation. Expanded HGNN proposes a `V13` missingness flag, `DeviceType=mobile` indicator, prior transaction velocity and prior `card1` reuse. AGAEP-HGNN uses the same initial and expanded HGNN vectors for comparable discriminator inputs. All three configurations are explicitly marked conditional offline experiments. They assume each source is observable at transaction time in the offline training split; this assumption is unverified for production and confers no approval.

## Temporal and entity policies

`TransactionDT` is a relative raw offset with unverified units and origin. Historical context for a transaction at $t$ may use observations at $s<t$ only. Tied-offset transactions are processed as one batch from the previous state; state updates occur after the batch. At cold start, count is zero and recency is missing for present entities. Phase 4D implements a provisional raw-offset window and sequential state; its width remains unvalidated. Historical fraud labels are forbidden until label maturity and serving availability are established.

Entity vocabularies are proposed to fit on training only, with per-type namespaces and distinct `__MISSING__` and `__UNSEEN__` tokens. These are policy names, not fitted vocabularies. Relation ablation, degree caps and neighbor sampling are proposed hub experiments motivated by Notebook 08; no graph control is selected or implemented. The 15 [Phase 3B model risks](phase_3b_eda.md) remain open.

## Validation and next step

The configuration validator rejects target/identifier inputs, raw temporal values as direct inputs, invalid roles or model references, wrong scalar count, unavailable or noneligible sources, non-training fit scope, same/future historical observations and any attempt to mark these proposals approved. Offline controls require training-only fit, strictly prior history, batch-before-update ties and no future graph context. Synthetic tests cover tied batches, cold start, entity policy and separate artifact schemas. The first notebook confirms zero approved inputs; it predates the later eligibility and preprocessing implementations. Historical serving behavior and chronological candidate evaluation must precede any owner approval.

## Phase 4B numerical implementation

The executed [numerical notebook](../notebooks/feature_engineering/02_numerical_preprocessing.ipynb) and `numerical.py` implement conditional offline numerical fitting. Configuration fixes the order: normalize nonfinite values, capture selected missingness flags, apply domain-checked `log1p`, impute with training median for graph inputs, then apply **either** StandardScaler or RobustScaler. Entirely missing columns reject by default or use an explicit zero fallback; zero variance/IQR uses unit scale. Observed outliers are preserved. XGBoost keeps native NaNs and raw scale by default; an explicit alternative may replace `amount_raw` with `amount_log1p`, and its `V13` flag is optional. Training medians and scale statistics are saved with train/config/contract hashes and read back before transformation; held-out synthetic tests verify no refit.

The graph initial proposal still has six dimensions, but Phase 4B emits only its five numerical components; Phase 4C supplies the categorical sixth below. The optional `V13` missingness flag belongs to the expanded proposal. AGAEP-HGNN numerical outputs match HGNN. The notebook uses 413,378 training rows: `D7` is missing in 386,632 (93.53%), identity availability is 26.59%, `V13` is missing in 61,214, and amount skewness is 17.64 raw versus 0.50 after `log1p`. For `C1`, robust center/scale are 1.0/2.0; standard mean/scale are 15.881/155.090. These are descriptive, not performance results. The nine columns over 95% missingness are not automatically removed. Serving availability, masked semantics, historical inputs, categorical utility and all 15 model risks remain unresolved; no final feature selection or production approval follows.

## Phase 4C categorical implementation

The executed [categorical notebook](../notebooks/feature_engineering/03_categorical_preprocessing.ipynb) and `categorical.py` fit type-preserving category counts on the same verified training split. Exact strings retain case and whitespace; empty strings and nonfinite integral-code values are missing, while fractional or mixed-type nominal codes reject. Missing/unknown/rare have reserved indices 0/1/2; frequent per-field categories start at 3. The configurable threshold is 20 training rows, independent of EDA's descriptive 200-row screen. Normalized frequency is training count divided by 413,378; rare frequencies use pooled rare count and unseen frequency is zero. A separate state sidecar retains missing/rare/unseen distinctions. These are global training-fitted mappings, not point-in-time historical entity frequencies; chronological subfolds must refit on their training portion.

| Source | Observed / rare categories | Rare rows | Missing rows |
|---|---:|---:|---:|
| `ProductCD` | 5 / 0 | 0 | 0 |
| `card1` | 12,242 / 10,209 | 45,808 | 0 |
| `card2` | 500 / 3 | 26 | 6,520 |
| `addr1` | 318 / 237 | 742 | 47,518 |
| `P_emaildomain` | 59 / 0 | 0 | 64,296 |
| `R_emaildomain` | 60 / 7 | 87 | 310,337 |
| `DeviceType` | 2 / 0 | 0 | 305,981 |
| `DeviceInfo` | 1,546 / 1,306 | 5,759 | 322,016 |

XGBoost receives deterministic integer codes with categorical feature-type `c`; the [official Python API](https://xgboost.readthedocs.io/en/release_3.2.0/python/python_api.html) documents that declaration. At Phase 4C, runtime compatibility was pending. Phase 5 subsequently verified native categorical `DMatrix` compatibility in the CPU environment and benchmark; see the [Phase 5F evidence](phase_5f_xgboost_dvc.md). The HGNN/AGAEP-HGNN sixth scalar is the meaningful `ProductCD=C` indicator, not a category index: observed frequent C maps to 1; other, missing, rare and unseen map to 0 under this explicit model-specific projection, while the state sidecar retains their distinctions. This fallback remains provisional. Typed entity indices are separate per field and are not graph vocabularies or embeddings. Production availability, category utility, hub controls and all 15 model risks remain open.

## Phase 4D — Point-in-time historical implementation

The [historical notebook](../notebooks/feature_engineering/04_historical_features.ipynb) executes the label-free implementation on the verified training split. `configs/features/historical.yaml` proposes a 10,000-unit raw-offset window, `card1` and `card2` typed entities, and `DeviceType` as the prior associated entity. This is an offline experiment, not a validated calendar duration or approved serving policy.

For an entity value $e$ at offset $t$, prior count uses all rows with $s<t$; rolling count uses $t-W\le s<t$. Recency is $t-\max(s)$ over prior rows. Mean and population standard deviation use finite prior amounts; current-to-prior mean ratio is missing if the denominator is zero. First-seen is one when prior count is zero. The distinct-association count uses nonmissing prior `DeviceType` values for `card1`. Global transaction velocity uses the same rolling window without an entity key. Missing entity values produce missing entity features rather than a shared identity; present cold-start entities get zero counts and missing recency/moments.

The Python state holds pending tied-offset updates until a later offset, including across chunks. Typed keys and exact values avoid namespace collisions and rare-category merging. `TransactionID` appears only in the output alignment column. The two existing proposal names, `txn_velocity_prior` and `card1_reuse_prior`, remain in their original model vectors; other outputs are exploratory and no model vector or contract was changed. The Parquet and deterministic metrics under `artifacts/feature_engineering/historical/` are Git-ignored and record input/output hashes and descriptive distributions; execution logs report runtime and memory. The window, value of these features, production availability, entity interpretation and all 15 model risks remain open.

The verified 413,378-row training run produced median global velocity 576 and median prior `card1` reuse 217; 12,242 rows were first-seen for `card1`. The 5th–95th percentiles were 127–1,083 for velocity and 1–4,232 for reuse. These are descriptive distributions, not evidence of model utility.

## Phase 4E — Experimental model-specific assembly

The [model feature notebook](../notebooks/feature_engineering/05_model_feature_preparation.ipynb) loads existing fitted numerical/category artifacts and verifies the Phase 4D historical artifact against the training hash, configuration and row count. `configs/features/model_features.yaml` separately proposes XGBoost baseline (five numerical plus three native categorical, 8 columns) and expanded (+global velocity and prior card1 reuse, 10 columns). HGNN initial retains the existing five numerical plus `ProductCD=C` scalar (6 columns); expanded adds `V13` missingness, `DeviceType=mobile`, velocity and card1 reuse (10 columns). AGAEP-HGNN uses identical corresponding columns and values. No source contract, original model vector or production approval changes.

Matrices contain no target, raw time, `TransactionID` or graph entity identifiers. IDs are a separate alignment artifact, category and missing states are sidecars, and XGBoost categorical types are `c`. XGBoost retains native numerical missing values. Graph scalars must be finite: the expanded `DeviceType=mobile` experiment maps missing/unknown/rare to zero with a state sidecar; missing card1 history maps to zero with a separate missing indicator sidecar. This resolves neither the original blocked candidate's production policy nor entity availability.

On 413,378 training rows, XGBoost baseline has 273 missing `D1` and 61,214 missing `V13` values; graph matrices are finite. No candidate was constant or at least 99% dominated by one value. The strongest expanded graph numerical correlation was `identity_available_float` versus `v13_missing_flag` ($r=0.680$); none reached the descriptive $|r|\ge0.9$ screen. These observations do not select or reject features. Four physical matrices plus two AGAEP-HGNN schemas referencing identical HGNN matrices, state sidecars, fitted-artifact references and hashes are Git-ignored under `artifacts/feature_engineering/model_features/`. Chronological ablation and XGBoost runtime compatibility were pending at Phase 4E and were subsequently exercised in Phase 5. Serving availability, graph hub controls and all 15 model risks remain open.

## Phase 4F — DVC feature lineage

The DVC graph retains `ingest → temporal_split` and adds two train-only siblings: `fit_preprocessing` reads the training Parquet, split manifest, feature contract and preprocessing configuration, then versions three numerical and one categorical fitted-parameter JSON files; `historical_features` reads the same training source plus the historical configuration and versions a point-in-time Parquet with deterministic metrics. `model_features` depends on both stages, the separate model configuration and their artifacts, then versions the matrix directory. It stores four physical matrices, two AGAEP-HGNN alias schemas, alignment IDs, state sidecars, feature schemas and descriptive assessment. Each stage declares its relevant Python modules, `pyproject.toml` and `uv.lock`; a model-only configuration change need not rerun fitting or history.

Run `uv sync --locked --group feature-engineering`, then `dvc repro -s fit_preprocessing`, `dvc repro -s historical_features`, and `dvc repro -s model_features` when the verified training split already exists. `dvc status` confirms the complete graph. The local sandbox may need `DVC_SITE_CACHE_DIR=/private/tmp/dvc-site-cache`; this changes only DVC's writable site cache, not source artifacts or remote storage. On another macOS or Linux host, use a writable site cache and the locked feature-engineering group; GPU/CUDA is not required for these stages. DVC records deterministic content hashes and schemas, while console logs carry volatile runtime and peak RSS. The existing training Parquet SHA-256 remained unchanged; no validation or test split enters these stages. All 15 model risks remain open.
