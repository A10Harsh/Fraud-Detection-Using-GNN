# Phase 4A-1: feature inventory and contracts

## Scope

This step records every chronological training column, its semantic roles, candidate model use and unresolved decisions. It implements contract validation and a reproducible inventory only. Phase 4A-2 defined the [preprocessing architecture](phase_4a_preprocessing_architecture.md); Phase 4A-3 adds conditional offline eligibility. The [Phase 3B EDA report](phase_3b_eda.md) supports proposals; the [validation policy](project_validation_policy.md) supplies later model gates.

## Dataset access and provenance

`python -m fraud_detection.features.inventory --repo-root .` locates `train.parquet` through `params.yaml` and checks its SHA-256 and row count against `data/splits/split_metrics.json`. The loader reuses the training-only access guard. It reads the existing `01_column_profile.csv` and `08_entity_profiles.csv` for missingness, cardinality and typed-entity evidence, checking their columns against the current training schema. No raw, merged, validation, internal-test or Kaggle-test transaction data is loaded. Existing aggregate drift reports informed earlier recommendations but are not needed by this command.

Notebook 01's `unique_count` includes the null category. Inventory cardinality subtracts that category when a column has missing rows; Notebook 08's 14 observed entity cardinalities are cross-checked. Missingness percentages use 413,378 training rows. Profiles are EDA evidence, not production transformations.

## Inventory results

| Measure | Verified result |
|---|---:|
| Training columns / inventory rows / unique names | 435 / 435 / 435 |
| Training Parquet SHA-256 | `877cbd85d82d30a954fe9ef3f438427e176509ae0bcd5105bb9bbd4619a5266c` |
| Training transactions | 413,378 |
| Proposed typed entity fields | 14 |
| Decision status: excluded / proposed / unresolved / approved | 2 / 17 / 416 / 0 |
| Availability: unavailable / unknown / available | 1 / 434 / 0 |
| Unknown semantic classifications | 417 |
| Proposed applicability per XGBoost / HGNN / AGAEP-HGNN | 432 / 432 / 432 |
| Unresolved-features CSV rows | 434 |
| Phase 4A-3 offline eligibility: conditional / context only / excluded | 432 / 1 / 2 |

Semantic roles overlap: 392 anonymized numeric, 38 nominal categorical, 14 graph entity, and one each for continuous numeric, discrete numeric, temporal, identifier and target; 417 also carry `unknown`. Proposed model applicability is a review field, not an approved production input list. The current contract has no approved production features.

## Contract structure

[`configs/features/feature_contract.yaml`](../configs/features/feature_contract.yaml) explicitly names all 435 source columns. Defaults expand into each definition. Validation requires a name, source columns, semantic roles, feature kind, model families, prediction-time availability and evidence, transformation/missing/unknown policy candidates, leakage risk, decision status and justification, required validation, validation evidence and approval reference. Entity definitions also need a unique type namespace and documented interpretation. Kinds are raw, derived, historical, metadata, target and entity; supported models are XGBoost, HGNN and AGAEP-HGNN.

The 14 proposed relations use separate `card1`–`card6`, `addr1`/`addr2`, purchaser/recipient email, device/device type and OS-like/browser-like namespaces. Notebook 08's observed degree, singleton and missingness values are included as descriptive hub/sparsity evidence. Shared codes do not establish person or device identity. No vocabularies, edges or embeddings are built.

| Role | Current interpretation |
|---|---|
| `identifier` | Transaction key metadata, excluded from direct inputs |
| `target` | Fraud outcome, excluded from inputs |
| `temporal` | Relative `TransactionDT` ordering only |
| `continuous_numeric` | Recorded transaction amount |
| `discrete_numeric` | Boolean identity-availability indicator |
| `nominal_categorical` | Product, card/address/domain/device codes or masked categories |
| `ordinal_candidate` | Supported by the schema; no ordering is assumed yet |
| `graph_entity` | One of the 14 proposed typed relation attributes |
| `anonymized_numeric` | Masked numerical C, D, V, distance or identity field |
| `unknown` | Semantic meaning requires review; may coexist with another role |

Numeric storage does not make `card1`–`card3`, `card5` or `addr1`/`addr2` continuous measurements. Masked `id_30`/`id_31` remain uncertain despite OS-like/browser-like observations. Role validation accepts multiple distinct roles and rejects unknown role names.

Generated, Git-ignored outputs under `artifacts/feature_engineering/` are `feature_inventory.parquet`, `feature_inventory_summary.json` and `unresolved_features.csv`. The summary stores the training hash, coverage, overlapping role/model counts, status counts, unresolved names and run resources.

## Decisions and leakage rules

- `proposed` means an EDA or technical candidate; `unresolved` records uncertain meaning, availability or suitability. Separate `experimental_eligibility: conditional` permits only offline training-split study under the explicit transaction-time availability assumption and leakage controls. It is neither evidence of serving availability nor production approval. `approved` still needs established prediction-time availability, evidence for every required validation and an explicit project-owner approval reference.
- `TransactionID` is excluded identifier metadata; `isFraud` is an unavailable target and excluded from inputs. `TransactionDT` is relative temporal metadata with no assumed seconds, hours, days or direct model use.
- `TransactionID` and `isFraud` are experimentally excluded; `TransactionDT` is context only for strictly earlier historical ordering and never a direct input. Unavailable attributes cannot apply to models. Full-training retrospective target statistics cannot become transaction-time inputs. The validator rejects experimental use without a stated assumption or with prohibited leakage, and production input lists still require explicit approval and availability.

## Open decisions and Phase 4A-2 readiness

Prediction-time availability remains unverified for 434 fields. Masked numerical/category meanings remain uncertain for 417 fields. The `TransactionDT` unit/origin, label maturity, entity relation utility, hub handling and unknown-value behavior need later evidence. No additional masked field is claimed unavailable or leakage-safe without evidence; constant `V107` remains a review candidate per EDA. All 15 Phase 3B model risks remain open. Phase 4A-3 changes offline eligibility policy only; transformations and final feature selection remain pending.
