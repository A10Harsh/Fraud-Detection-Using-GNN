# Phase 4A-2: proposed preprocessing architecture

## Scope and inputs

This phase defines schema-validated **plans**, not fitted transformations or final feature selection. It reads the Phase 4A-1 [feature contract](../configs/features/feature_contract.yaml), its ignored [training inventory](../artifacts/feature_engineering/feature_inventory.parquet), training Parquet and split manifest for hash verification, and existing [EDA reports](phase_3b_eda.md). Validation, internal test, Kaggle test, raw and merged transactions are outside the architecture review. The [model validation policy](project_validation_policy.md) remains the later acceptance gate.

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
| 6 | $1[\mathrm{ProductCD}=C]$ for known products | Missing/OOV policy blocked | Supported product segment; nominal code, no numeric ordering. |

All medians, IQRs and category support would be fitted on training only. A scalar category indicator cannot express a separate unknown state; the six-vector is blocked until fallback behavior is defined. Expanded HGNN proposes a `V13` missingness flag, `DeviceType=mobile` indicator, prior transaction velocity and prior `card1` reuse. AGAEP-HGNN uses the same initial and expanded HGNN vectors for comparable discriminator inputs. All three configurations are explicitly marked conditional offline experiments. They assume each source is observable at transaction time in the offline training split; this assumption is unverified for production and confers no approval.

## Temporal and entity policies

`TransactionDT` is a relative raw offset with unverified units and origin. Historical context for a transaction at $t$ may use observations at $s<t$ only. Tied-offset transactions are processed as one batch from the previous state; state updates occur after the batch. At cold start, count is proposed as zero and recency as missing. Window widths and exact state implementation remain open. Historical fraud labels are forbidden until label maturity and serving availability are established.

Entity vocabularies are proposed to fit on training only, with per-type namespaces and distinct `__MISSING__` and `__UNSEEN__` tokens. These are policy names, not fitted vocabularies. Relation ablation, degree caps and neighbor sampling are proposed hub experiments motivated by Notebook 08; no graph control is selected or implemented. The 15 [Phase 3B model risks](phase_3b_eda.md) remain open.

## Validation and next step

The configuration validator rejects target/identifier inputs, raw temporal values as direct inputs, invalid roles or model references, wrong scalar count, unavailable or noneligible sources, non-training fit scope, same/future historical observations and any attempt to mark these proposals approved. Offline controls require training-only fit, strictly prior history, batch-before-update ties and no future graph context. Synthetic tests cover tied batches, cold start, entity policy and separate artifact schemas. The notebook runs against the training inventory and confirms zero approved inputs; it predates the eligibility correction. Later work must implement and test transformations, historical state, unknown handling and chronological candidate evaluation before a feature can seek owner approval.

## Phase 4B numerical implementation

The executed [numerical notebook](../notebooks/feature_engineering/02_numerical_preprocessing.ipynb) and `numerical.py` implement conditional offline numerical fitting. Configuration fixes the order: normalize nonfinite values, capture selected missingness flags, apply domain-checked `log1p`, impute with training median for graph inputs, then apply **either** StandardScaler or RobustScaler. Entirely missing columns reject by default or use an explicit zero fallback; zero variance/IQR uses unit scale. Observed outliers are preserved. XGBoost keeps native NaNs and raw scale by default; an explicit alternative may replace `amount_raw` with `amount_log1p`, and its `V13` flag is optional. Training medians and scale statistics are saved with train/config/contract hashes and read back before transformation; held-out synthetic tests verify no refit.

The graph initial proposal still has six dimensions, but this phase emits only its five numerical components. `ProductCD=C` needs categorical policy work; the optional `V13` missingness flag belongs to the expanded proposal. AGAEP-HGNN numerical outputs match HGNN. The notebook uses 413,378 training rows: `D7` is missing in 386,632 (93.53%), identity availability is 26.59%, `V13` is missing in 61,214, and amount skewness is 17.64 raw versus 0.50 after `log1p`. For `C1`, robust center/scale are 1.0/2.0; standard mean/scale are 15.881/155.090. These are descriptive, not performance results. The nine columns over 95% missingness are not automatically removed. Serving availability, masked semantics, historical and categorical inputs, and all 15 model risks remain unresolved; no final feature selection or production approval follows.
