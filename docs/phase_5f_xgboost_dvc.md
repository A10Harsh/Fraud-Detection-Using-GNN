# Phase 5F — Reproducible XGBoost benchmark

Phase 5 is complete as an **offline experimental benchmark**. The three DVC stages extend the existing `ingest → temporal_split → fit_preprocessing / historical_features → model_features` graph:

| Stage | Inputs and control | Deterministic outputs |
|---|---|---|
| `xgboost_validation_features` | Immutable train/validation splits and manifest, frozen train-fitted numerical/category artifacts, strictly-prior historical replay, ten-feature config | `artifacts/xgboost/benchmark/validation_features.parquet`, `validation_schema.json` |
| `xgboost_benchmark_train` | DVC train matrix and saved validation features, fixed seed-42 Phase 5C CPU/early-stopping protocol | `model.json`, `training_record.json` |
| `xgboost_benchmark_evaluate` | Serialized model, aligned train/validation labels and features, Phase 5C AP reference | `metrics.json`, `manifest.json` |

The validation stage replays training history into later validation with strictly earlier raw `TransactionDT` offsets and batch-before-update ties. It verifies the train-derived historical artifact and retains `TransactionID` for alignment only. Training loads the saved validation matrix; it does not refit preprocessing. The model keeps the ten ordered features and three categorical `c` declarations. The benchmark configuration references the Phase 5C expanded unweighted run `b51309ae8b704a7d8cf3f4de914da0c2` without changing its methodology. The original Phase 5B–5E models and records remain untouched.

After installing the locked CPU environment with `uv sync --locked --group ingestion --group eda --group feature-engineering --group xgboost-cpu`, run:

```bash
DVC_SITE_CACHE_DIR=/tmp/dvc-site-cache dvc repro xgboost_benchmark_evaluate
DVC_SITE_CACHE_DIR=/tmp/dvc-site-cache dvc status
mlflow ui --backend-store-uri "sqlite:///$PWD/models/xgboost/phase5b/mlflow.db" --host 127.0.0.1
```

DVC tracks content hashes, dependency invalidation, the deterministic JSON model, metrics and manifest. Runtime, peak process RSS, Git working-tree state and MLflow run IDs are volatile and stay under ignored `models/xgboost/phase5f/` or the existing ignored local SQLite store. The Phase 5F MLflow experiment records the actual Git commit/status, Python and major dependency versions, split and feature hashes, lock hash, configuration, seed, ordered schema, metrics and model artifact. Older Phase 5D metadata was not rewritten. `dvc repro` does not run Optuna or historical eight-model experiments; routine CI uses only synthetic fixtures and does not access the full IEEE-CIS data or a DVC remote.

The reproduced model matches the Phase 5C frozen JSON SHA-256 `9637b9095ed27030c26b22c291e642a229e48d63644cfa12b72a7a6cd46f287a`, with best iteration 288 (289 prediction rounds). It reproduces training AP 0.61897 and chronological validation AP 0.38966 at diagnostic threshold 0.5. Validation ROC-AUC is 0.85406; precision 0.72783, recall 0.23471, FPR 0.00312 and recall at 1% FPR 0.32873. The split and feature hashes are in the manifest. These results establish an experimental XGBoost reference for later HGNN and AGAEP-HGNN comparisons, not a production champion.

Phase 5E's four validation windows show expanded-model AP falling 0.54495 → 0.27193 and AP/prevalence lift falling 15.92 → 8.86. This is direct evidence that the existing **population drift/temporal generalization risk remains open**. The windows are exploratory slices, not an independent test or Phase 11 stress test; changing prevalence does not by itself explain the full decline. Other limitations remain: unverified production feature availability, anonymized feature semantics, validation-used early stopping, one local CPU environment, unresolved calibration and threshold selection, and no internal-test evaluation. All 15 model risks remain open, and no feature or model is approved for production.
