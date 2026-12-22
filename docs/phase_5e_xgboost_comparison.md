# Phase 5E — Frozen XGBoost comparison

Phase 5E reads the existing Phase 5B, 5C, 5D and regularization challenger models. It does not train, tune, calibrate or promote a model. Run `uv run --no-sync python -m fraud_detection.models.comparative` after the existing train-only feature DVC stages are current. Output remains under ignored `models/xgboost/phase5e/`: `comparison.json`, `artifact_manifest.json` and `temporal_performance.png`. The [notebook](../notebooks/modeling/05_xgboost_comparative_evaluation.ipynb) reads these outputs sequentially.

All eight candidates use training SHA-256 `877cbd85d82d30a954fe9ef3f438427e176509ae0bcd5105bb9bbd4619a5266c`, later validation SHA-256 `640d1465dfae3c94155f1798b5c0074e9ae8d94b8a44adea825defeee4f11ed6`, seed 42 and threshold 0.5. Existing MLflow run metadata, feature order, model and preprocessing checksums, and saved versus recomputed metrics are checked. The regularization challenger is comparable on the same split and threshold, although its original summary retained only AP; other diagnostics were recomputed. Phase 5D used training-only temporal folds for search, then one original validation evaluation. Phases 5B/C and the challenger used original validation for early stopping, so the ranking remains exploratory and is not an unbiased test estimate.

| Candidate | Features | Validation AP | ROC-AUC | AP gap | MLflow run ID |
|---|---:|---:|---:|---:|---|
| Phase 5C expanded unweighted | 10 | 0.38966 | 0.85406 | 0.22931 | `b51309ae8b704a7d8cf3f4de914da0c2` |
| Without card1 reuse | 9 | 0.38765 | 0.85038 | 0.21373 | See manifest |
| Without transaction velocity | 9 | 0.38738 | 0.85477 | 0.25069 | See manifest |
| Regularization challenger | 8 | 0.38466 | See `comparison.json` | 0.20098 | `ac8ad9ee724a443f95f42cffb7a81b47` |
| Phase 5D optimized | 10 | 0.38032 | 0.83856 | 0.17223 | `6d55fc733160403f8d46113ecc0af03b` |
| Phase 5B unweighted | 8 | 0.37710 | 0.84991 | 0.20836 | `97c09fde4c3e493695c6e77178a234fb` |
| Phase 5C expanded weighted | 10 | 0.35735 | 0.84426 | 0.14892 | `ad9ab9c8b0874238b61d59bc08e7516b` |
| Phase 5B weighted | 8 | 0.35545 | 0.84323 | 0.12367 | `c409ffb38c4540a094a504951773a6fe` |

The expanded unweighted model is the leading **experimental XGBoost reference by validation AP**, not a production champion. Phase 5D search used 885.60 s across pilot and continuation; final training used 21.50 s. The search summary reports 807.52 MB peak RSS, while the final selected-model run reports 1076.70 MB; these process-level peaks are not per-model allocation. The challenger did not record peak RSS. Complete metrics, confusion matrices, model tree/node counts, runtimes and memory are in `comparison.json`. The manifest records every retained model's local and MLflow artifact, SHA-256, ordered names/types, preprocessing hashes, parameters, rounds, dataset hashes, dependency versions, recorded Git commit and limitations. Phase 5D's final MLflow run did not record a Git commit or software-version tags; the manifest marks these `not_recorded` rather than inferring training-time versions. Phase 5C and 5D frozen models remain available for later model-family comparison.

## Exploratory temporal diagnostics

Each validation window holds complete raw `TransactionDT` groups. The four windows contain 22,145, 22,145, 22,146 and 22,145 transactions. No window refits transforms, models or thresholds. AP lift is AP divided by that window's fraud prevalence; it helps read AP alongside changing base rates, but does not remove all population effects.

| Window | Fraud prevalence | Expanded AP / lift | Optimized AP / lift |
|---|---:|---:|---:|
| 1 | 3.423% | 0.54495 / 15.92 | 0.53891 / 15.74 |
| 2 | 3.771% | 0.39500 / 10.48 | 0.38338 / 10.17 |
| 3 | 3.472% | 0.33425 / 9.63 | 0.33426 / 9.63 |
| 4 | 3.071% | 0.27193 / 8.86 | 0.25566 / 8.33 |

Expanded versus optimized window AP population standard deviations are 0.10128 and 0.10344. ROC-AUC, fixed-threshold precision/recall/FPR and recall at 1% FPR also vary; see the output. The decline through later windows raises a temporal generalization concern, without establishing a drift cause or replacing Phase 11 stress tests.

## Optimization audit and limitations

The seed-42 TPE study attempted 30 trials: 15 complete, 15 pruned, zero failed, with 27 distinct parameter sets. Trial pairs `(2,5)`, `(3,6)` and `(4,7)` repeated exactly after pilot resumption. The code rebuilt a seeded sampler, restoring the study records but not its in-memory random state. Future studies should persist sampler state or guard duplicate configurations. This audit changed no historical record and ran no trial. Two selected-trial folds reached the 500-round limit; the median rule selected 500 rounds, so an unconstrained optimum is unknown. The final optimized validation AP trailed Phase 5C by 0.00934 despite a smaller train–validation gap.

All 15 model risks remain open. Feature semantics and production-time availability are unverified; threshold selection, calibration, independent internal-test evaluation, graph comparison, model promotion and formal stress testing remain pending in their assigned phases.
