# Pre-Phase 6 repository audit

Audit date: 2026-12-23. Scope: Phases 1–5 maintenance only. Branch: `feature/pre-phase-6-cleanup`, based on `feature/phase-5-xgboost-benchmark`. No merge or Phase 6 implementation is included.

## Findings and disposition

| Priority | Finding | Disposition |
|---|---|---|
| High | README claimed model training was pending and CI excluded model dependencies, contradicting completed Phase 5 and the CPU workflow. | Corrected status and CPU installation/CI instructions. |
| Medium | Architecture, stack, evaluation policy and Phase 5 results were repeated in README. | README now links to the roadmap, validation policy and phase evidence; retains operational entry points. |
| Medium | Phase 4 runtime-compatibility and historical-state wording remained stale; TD-11 did not distinguish implemented benchmark from pending acceptance. | Clarified historical versus current scope without changing historical decisions or results. |
| Medium | Categorical transformation mixed strategy selection, frequency calculations and output validation; numerical fit/transform duplicated input preparation. | Extracted focused functions within the existing modules, preserving schemas, operations and error ordering. |
| Low | Two identical streaming checksum functions and four identical peak-RSS helpers exist across phase pipelines. | Deferred consolidation: tiny helpers do not justify widening imports and DVC invalidation during this focused change. |
| Low | Empty package placeholders and overlapping `config/`/`configs/` naming look redundant. | Retained: placeholders reserve roadmap boundaries; application defaults and feature/model contracts serve different roles. No file was conclusively obsolete. |
| Medium | Five remaining C901 findings and long orchestration/validation functions. | Reviewed as explicit schema guards or phase workflows; retained to avoid fragmenting policy or changing behavior merely to satisfy a size heuristic. |

Ruff found no unused imports. An AST inventory covered all source functions and exact duplicate bodies. This is a maintenance audit, not proof that every runtime path or configuration key is used. No files, datasets, models, notebooks, experiment records, DVC metadata or stashes were removed. No dependencies, feature definitions, model parameters, thresholds or methodology changed.

## Size and complexity

Physical line counts include blank lines and docstrings. Function spans use Python AST start/end lines. Complexity uses Ruff C901 with its default threshold of 10; it is an advisory review separate from configured lint gates.

| File | Before | After |
|---|---:|---:|
| `README.md` | 247 | 117 |
| `docs/pre_phase_6_audit.md` | 0 | 81 |
| `docs/phase_3_temporal_splitting.md` | 40 | 40 |
| `docs/phase_4a_preprocessing_architecture.md` | 94 | 96 |
| `docs/project_overview.md` | 183 | 183 |
| `docs/technical_specification.md` | 87 | 87 |
| `docs/technical_decision.md` | 249 | 249 |
| `src/fraud_detection/features/categorical.py` | 378 | 401 |
| `src/fraud_detection/features/numerical.py` | 345 | 349 |
| `tests/test_categorical_preprocessing.py` | 287 | 308 |

This audit is the only new file. `AGENTS.md` remains 249 lines; all core Markdown files stay below 250. The categorical module now crosses the 400-line review indicator: keeping its cohesive mapping, persistence and validation functions together is preferable to a new module solely to reduce line count.

| Function | Lines before → after | Complexity before → after |
|---|---:|---:|
| `transform_categorical` | 102 → 57 | 15 → 6 |
| `fit_numerical` | 74 → 66 | 10 → 8 |
| `transform_numerical` | 52 → 44 | 11 → 9 |

New categorical schema and frequency helpers have 37/27 lines and complexity 9/6. Shared numerical preparation has 18 lines and complexity 3. Repository C901 findings decrease from seven to five: `validate_contract` (11), `_validate_candidate_fields` (11), `_validate_categorical_config` (12), `_validate_numerical_model` (12), and ingestion `profile` (11). The advisory complexity command therefore still exits nonzero; no ignore or relaxed threshold was added.

The other modules above 400 lines are `features/contracts.py` (507) and `models/xgboost.py` (428). Their schema/approval and model/provenance boundaries remain intact. Long orchestration functions in feature assembly, training, ablation, optimization and comparison keep their explicit phase sequence; EDA drift/entity functions retain their statistical calculations. Future edits should target specific defects or measurable costs rather than split them mechanically.

## Documentation and notebook review

The overview remains the source for architecture and phase progress, the decision register for historical choices, and the validation policy for risk/acceptance gates. Phase 5E/5F retain actual metrics, sampler-resumption duplication, missing historical metadata, temporal degradation and production limitations. The temporal-split reproduction example now targets its own stage rather than the entire expanded pipeline.

All 20 notebooks have section headings, sequential saved execution counts and no saved error outputs. Their Markdown explains methods and separates exploratory findings from production approval; reusable preprocessing/model operations already live in modules. Notebook source, outputs and execution metadata remain byte-for-byte unchanged. No notebook was re-executed or historical result rewritten.

Configuration review covered YAML contracts, `pyproject.toml`, DVC stages, MLflow boundaries and CPU GitHub Actions. The locked CPU group remains separate from Torch/PyG training. Existing seeds, schemas, native category types, temporal restrictions and platform-compatible dependency declarations are unchanged. No Apple Silicon dependency change was needed; this audit does not add cross-platform execution evidence.

## Verification

The shell could not find `uv`; checks used the existing `.venv` executables (Python 3.11.14, Ruff 0.17.7) without installing or changing dependencies.

- Baseline: 165 tests passed; configured Ruff lint/format and pre-commit passed; DVC reported up to date.
- Focused preprocessing/assembly suite: 22 tests passed before adding two frequency regression cases.
- Differential regression: 22 exact old/new transform comparisons covered native codes, entity indices, normalized/raw frequencies, both graph indicators and all numerical model variants. Numerical fitted parameters and manifests matched.
- Added regression coverage checks pooled support for multiple rare categories, missing support, unseen zero support and frozen training counts under normalized/raw output.
- Final full suite: **167 passed**, one existing MLflow/SQLAlchemy `noload` deprecation warning; synthetic DVC reproduction tests included.
- Final configured Ruff lint/format, pre-commit and `git diff --check` passed. The separate C901 review still reports the five findings above.
- All 70 internal Markdown links/anchors resolve; all 20 notebooks pass nbformat schema validation. No notebook execution was needed.
- All 69 captured hashes of feature/benchmark artifacts, notebooks, feature/model YAML, DVC declarations/lock and uv lock remain unchanged. Frozen benchmark predictions on all 88,581 saved validation rows are exactly equal before/after, including ordered feature names/types. This verifies the retained benchmark, not a new training run or every historical model.
- No held-out internal-test analysis or model retraining was performed. The existing notebook Git stash is retained.
- Code/test commit: `b125313` (`refactor: simplify categorical and numerical preprocessing`). Documentation is committed separately; use `git log -2 --oneline` on this branch for both references.

## DVC and reproducibility boundary

The final DVC status correctly identifies changed source dependencies in `fit_preprocessing`, `historical_features`, `model_features` and all three XGBoost benchmark stages. It reports no changed outputs. DVC pipeline declarations and lockfile remain untouched; the old lock is evidence of the previous source revision, not a reproduction claim for this cleanup.

Synthetic DVC tests exercise deterministic forced reproduction, no-op runs and selective invalidation. Full-data stage reproduction was deliberately not run: it would advance historical provenance and eventually retrain an already frozen benchmark. Existing artifact hashes and frozen-model predictions are checked separately. Refresh the production lock only through a deliberate, verified reproduction; do not manually mark changed code as reproduced.

## Remaining risks and readiness

All 15 model risks remain open. Validation-used early stopping, temporal performance decline, one local CPU environment, unverified serving availability, masked semantics, sampler resumption duplicates and missing historical Phase 5D metadata remain documented. Calibration, thresholds, independent internal-test evaluation and promotion belong to later phases.

The repository is ready to plan Phase 6 against the existing conditional feature contracts and frozen benchmark. Graph schema, time-available neighborhoods, unknown entities and hub policy still need their Phase 6 decisions and tests. This cleanup does not approve production use. The remaining DVC source invalidation must be carried explicitly until intentional reproduction.
