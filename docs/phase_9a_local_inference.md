# Phase 9A — Local checkpoint integration and validation inference

This report preserves the initial bounded integration scope. [Phase 9B/C](phase_9bc_comparative_evaluation.md) subsequently verified full-validation replay and performed comparison/calibration; [Phase 9D](phase_9d_heldout_evaluation.md) executed separately authorized frozen held-out evaluation. See [current public results](portfolio_results.md) rather than interpreting the earlier pending-work statements as current status.

## Evidence and compatibility

The downloaded `fraud_preprocessed.zip`, `full_training.zip` and `e4_training.zip` passed ZIP CRC checks. The preprocessing ZIP has five members; its four payload SHA-256 values match `manifest.json`, whose hash is `44214fa963b61f81409144c5a6f0ae216ee530fdff1172c960fc31c1e7eb3483`. Their 413,378 training and 88,581 validation IDs, raw offsets and labels match the repository's chronological split exactly. The standalone ten-feature matrices match both frozen repository HGNN matrices in the stated order after converting the repository's Float64 values to the checkpoint's Float32 input type. The typed entity cardinalities also match; all 14 value-to-index mappings were recomputed against training and validation source columns with zero mismatches. Each vocabulary is train-only; absent or unseen associations use `-1` with no shared node.

Checkpoint integrity checks load `best.pt` and `latest.pt` with PyTorch's `weights_only=True`, enforce shape-compatible state dictionaries, compare signatures to the preprocessing manifest, and reconcile epochs, histories, best AP and the E1 baseline hash. E1, E3 and E4 best epochs are 4, 4 and 11. The E3/E4 baseline hash matches the E1 best checkpoint SHA-256 `8af5ba02e08df8f7884291a6b7230aacf4690aa22256caf6f194b953b6729a24`. E1/E3 histories contain five epochs; E4 contains eleven. Both executed notebooks contain training outputs; the E4 notebook also records a `KeyboardInterrupt` while entering the optional recovery/training cell after saving epoch 11. Its exported best/latest checkpoints and 11-row history reconcile, but the interruption remains part of the evidence.

The checkpoint architecture is **not mathematically convertible** to the existing PyG HGNN: the standalone notebook uses explicit per-relation linear transforms, weighted mean, presence-normalized relation averaging and a different update order, while the production model uses `HeteroConv` with relation-specific `SAGEConv`. The standalone generator is also a different network. The standalone card1 vocabulary is numerically sorted, whereas the production graph's prefixed tokens are lexicographically sorted (for example, `1000, 1001, 1004` versus `i:1000, i:10000, i:10003`). Embedding indices therefore cannot be transplanted. `phase9a_standalone.py` preserves the notebook's clean discriminator and typed indices solely for inference; production model classes are untouched. The standalone `-1` code does not distinguish missing from unseen, although neither creates a shared node.

For an identical 256-seed CPU batch and the E1 best weights, the inference module's raw logits were bitwise equal to the executed notebook's model code (maximum absolute difference 0). This verifies the clean forward path on that batch; it does not verify full-validation metric parity.

## Inference and measured results

`phase9a_inference.py` verifies archives and frozen split/feature alignment, then replays validation seeds in chronological order. For each seed, indexed relation lookups end at the **left** raw-offset boundary, excluding tied and future transactions. Seed views are disconnected; historical validation observations can enter only later seeds. The NumPy RNG stream (`42 + 999`), batch size 256 and fanout 5 match the Kaggle validation loop. Clean E3/E4 inference uses their discriminator checkpoint; generator weights are strictly loaded for integrity but do not perturb validation edges. XGBoost uses the existing benchmark JSON model, frozen validation Parquet, best boosting round and raw margins.

On the local M2 CPU with `OMP_NUM_THREADS=1`, bounded inference over the first 4,096 validation rows took 0.793 s (E1), 0.832 s (E3), 0.862 s (E4) in the graph scoring loops; end-to-end setup and scoring took 3.66 s, excluding MLflow initialization. Linear extrapolation gives about 17–19 s per graph model, roughly 55 s for all three, plus archive loading, XGBoost and MLflow overhead. Hubs, cache effects and CPU load make this an estimate, not a full-run measurement. Generated Parquets and local MLflow runs are under ignored `models/phase9a/bounded_4096/`.

Recorded **full-validation** best AP: XGBoost 0.3896598104690921, E1 0.30348307576103345, E3 0.332733267113052, E4 0.3386839708665681. On the bounded **early-period prefix**, AP was XGBoost 0.523685, E1 0.440293, E3 0.464183 and E4 0.469205. These are different populations and the differences do not imply a reproduction failure or improvement. Full-validation metric comparison remains pending manual execution. The command writes actual AP/ROC differences against recorded best epochs to `evidence.json` and flags differences above 1e-6 for investigation; this tolerance is a reproducibility alert, not an acceptance criterion. The original Kaggle runs did not supply source MLflow run IDs or Git commits, so local MLflow records only observed archive/checkpoint hashes, saved configurations, row scope and computed metrics.

Run full inference independently from the repository root (this phase did **not** execute it):

```bash
OMP_NUM_THREADS=1 MLFLOW_DISABLE_AGENT_HINT=1 MPLCONFIGDIR=/private/tmp/phase9a_mpl \
  .venv/bin/python -m fraud_detection.models.phase9a_inference \
  --full-validation --output models/phase9a/full_validation
```

The command writes `xgboost_validation.parquet`, `e1_validation.parquet`, `e3_validation.parquet`, `e4_validation.parquet`, `metrics.json`, `evidence.json` and a local `mlflow.db` in the ignored output directory. Each Parquet contains aligned `TransactionID`, `TransactionDT`, `isFraud`, `raw_score` and `fraud_probability` columns. No held-out or Kaggle test data are read. Threshold 0.5 is reported only as the existing diagnostic reference; no threshold is optimized.

## Remaining controls

The full replay, full metric agreement, operating-point analysis and production feature availability remain unverified. The standalone source has no separately authenticated training code release or source Git provenance. All 15 model risks remain open; these offline outputs do not approve a model for deployment.
