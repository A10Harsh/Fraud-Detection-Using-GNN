# Phase 14A–14D — Frozen E4 MLOps and inference

## Scope and decision

The frozen E4 standalone Kaggle discriminator remains an **experimental candidate**. Its focal-training checkpoint, Platt calibrator and threshold `0.22193047404289246` are unchanged. Phase 14 packages and verifies this candidate, registers explicit local MLflow versions, and provides label-free chronological scoring. No held-out evaluation runs during DVC reproduction. The [Phase 9D report](phase_9d_heldout_evaluation.md) records breached held-out FPR and review-rate constraints. There is no production or champion approval; all 15 model risks remain open.

## Portable artifact contract

`artifacts/phase14/e4_inference_bundle.zip` is a deterministic ZIP (`e4_inference_bundle_v2`, fixed member order and timestamps). It contains:

| Member | Purpose |
|---|---|
| `e4_best.pt`, `e4_history.json`, `model_config.json` | Exact best E4 weights, recorded training history and standalone architecture/signature |
| `frozen_config.json` | Ten-feature order, typed source columns, frozen Platt coefficients, threshold and temporal sampler settings |
| `manifest.json`, `vocabularies.json` | Original training-only preprocessing manifest and independent typed entity vocabularies |
| `transactions.npz`, `temporal_index.npz` | Unlabeled training/validation features, IDs, raw offsets, entity IDs and time-sorted CSR associations |
| `history_card1.json` | Minimal raw `card1` history needed for strictly earlier reuse counts, including unseen validation values |
| `dependencies.json`, `provenance.json`, `bundle_manifest.json` | Installed dependency versions, `uv.lock` hash, observed source evidence and per-member SHA-256/size |

`labels.npz`, raw split tables, held-out transactions and duplicate graph topology are excluded. The loader checks ZIP CRC, member list and hashes, frozen source hashes, feature order, dimensions, entity index bounds, temporal order and checkpoint state/signature. It accepts the earlier verified v1 registry bundle for explicit rollback; v2 additionally checks `model_config.json`. The standalone weights are incompatible with the PyG HGNN architecture, as established in Phase 9A.

The v2 artifact has **29,120,938 bytes** and SHA-256 `abb87d650bb4d144e45158baa27b3c51014b6b43d393cfde0059ac0f47224bc5`. Regenerating it with unchanged inputs produced identical bytes.
The recorded local environment is Python 3.11.14, NumPy 2.4.6, Polars 1.44.2, PyTorch 2.15.0 and mlflow-skinny 3.18.1; the bundle records the exact `uv.lock` SHA-256. The loader validates artifact hashes and tensor contracts but does not claim cross-version numerical equivalence on remote CUDA.

## DVC and reproducibility

`e4_inference_bundle` depends on the two archived sources, frozen candidate/evidence, only the training and validation split tables required for card history, `uv.lock` and its packaging code. `e4_inference_verify` depends on that bundle, saved E4 validation predictions and inference/verification code. The latter replays all 88,581 chronological validation seeds in the original 256-seed batches and seeded fanout, then checks equivalent single/batch scoring on synthetic later records. Both stages were reproduced; `dvc status` reported “Data and pipelines are up to date.” No upstream stage or held-out evaluator was executed.

```bash
uv sync --locked --group ingestion --group eda --group feature-engineering --group training --group xgboost-cpu
OMP_NUM_THREADS=1 uv run --locked --no-sync dvc repro -s e4_inference_bundle e4_inference_verify
OMP_NUM_THREADS=1 uv run --locked --no-sync dvc status
```

The stage commands invoke `python` inside the active locked uv environment. This local sandbox had no `uv` executable, so verification used the existing `.venv` binaries on `PATH` with `DVC_SITE_CACHE_DIR=/private/tmp/phase14_dvc`. No dependency installation or upgrade occurred.
The two Kaggle source ZIPs and frozen Phase 9 selection/evaluation files are prerequisites produced or imported in earlier phases; this stage checks their hashes but cannot recreate the remote training run from raw data. They must be supplied with the repository checkout before DVC reproduction on another machine.

All 88,581 saved Phase 9A validation raw scores matched exactly (maximum absolute difference **0**, limit `1e-5`); synthetic single/batch difference was **0**. These checks establish artifact and structural inference parity, not production serving parity for all future feature feeds. The notebook repeats the first 64 rows for illustration; its smaller batch shape differed by at most `2.384185791015625e-7`, within tolerance.

## MLflow registration and rollback

Local registry `E4_Experimental_Candidate` in `models/phase9a/full_validation/mlflow.db` has **version 2** for the final v2 bundle (registration run `3cdb03a7e823400ebe1956df608206a3`). Version 1 is the earlier verified v1 bundle. Both load under explicit numeric versions and returned identical synthetic raw scores and calibrated probabilities. Choosing version 1 instead of version 2 is the tested rollback mechanism. Neither version has a production stage or champion alias.

The registration run records the checkpoint hash, model architecture, fanout, Platt method, frozen threshold, dependency/bundle artifact, held-out metric artifact and observed AP/ROC-AUC/FPR/Brier. It links Phase 9A validation run `326f1a7af847484aac655f7da3aa2af7`, Phase 9B/C selection run `09282c91ce93458c9123c283fa2d9651` and matching Phase 9D held-out run `abd8e1d493ab44ae98d0e786a8e99c96`. The original Kaggle training run ID is unavailable locally and is not fabricated.

```bash
OMP_NUM_THREADS=1 uv run --locked --no-sync python -m fraud_detection.models.phase14_registry
```

`load_version(tracking_db, 2)` loads the final version; passing `1` loads the prior compatible version. Registration is idempotent for a given bundle hash and deliberately separate from DVC because MLflow runs and version numbers are stateful.

## Unified scoring contract

`E4InferenceEngine(bundle)` loads and verifies artifacts once, initializes history with all 413,378 training and 88,581 validation observations **without labels**, and retains a seeded RNG. `score_one(record)` and `score_batch(records)` require raw source fields including `TransactionID`, raw `TransactionDT`, `TransactionAmt`, `identity_available`, `ProductCD`, `C1`, `D1`, `V13`, `DeviceType` and all 14 entity source columns. Missing values must be explicit `None`; `isFraud` is rejected. Frozen robust fits, strict-prior velocity and card1 reuse, typed vocabulary lookup, bounded indexed temporal sampling, isolated seed components and the frozen Platt transform are reused. The response includes raw logit, calibrated probability, frozen-threshold review flag, model version and known/missing/unseen status per entity type.

Rows must arrive in chronological raw-offset order. Every complete tied-offset group must be in one `score_batch` call; its members are scored before any enters history. A later call at the same offset is rejected. The engine does not coordinate state across processes or support retroactive events. A multi-offset call commits completed groups sequentially, so callers must recover from partial failure by restarting from a known state. Unseen and missing entities have no graph node; their statuses remain distinct. Forward/reverse and multi-hop message paths use only each seed's strictly earlier sampled rows. Labels never enter features or topology.

## Measured local checks and limitations

The executed [demonstration notebook](../notebooks/mlops/01_frozen_e4_inference.ipynb) uses only synthetic transactions after the frozen validation period. Focused synthetic tests cover chronological order, tied groups, batch parity, missing/unseen distinctions, label/schema rejection, isolated components, future exclusion and checksum tampering. On the local MacBook Air M2, an independent CPU process measured 0.687 s bundle/model startup, 5.75 ms for one seed, 3.67 ms for a tied batch of 32 and 12.51 ms for a tied batch of 256 (about 20,466 transactions/s). Peak process RSS was 704.4 MiB. These one-shot synthetic timings are **not** concurrency or production latency claims. Startup excludes Python import time. Peak RSS includes the full process and loaded dependencies.

The bundle contains transaction-level card1 history needed for point-in-time reuse counts; storage and transfer must be access controlled. Serving feature availability, concurrent history coordination, operational access controls, end-to-end online/offline parity, complete stress testing and promotion review remain pending. The held-out candidate does not meet frozen operating constraints. Phase 15 API/database work is outside this phase.
