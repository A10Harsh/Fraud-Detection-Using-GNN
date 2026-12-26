# Phase 7E.1 — Kaggle GPU training preparation

## Scope and observed local evidence

The `hgnn_validation_features` DVC stage replays the verified training history, then transforms **all 88,581 chronological validation rows** with training-fitted numerical and categorical parameters. Raw `TransactionDT` governs strictly earlier history; tied offsets update together. Six and ten feature vectors, labels, and entity replay inputs have separate Parquet files. Their manifest records split, fit, configuration and artifact hashes. The stage excludes internal and Kaggle test data.

The `hgnn_remote_bundle` stage copies the portable training graph, 14 typed vocabularies, 14 forward edge arrays, both training feature matrices, full validation inputs, frozen fits, eight configurations, `pyproject.toml`, and `uv.lock`. Reverse edges and the temporal index are reconstructed by `load_portable_views`. The bundle has **50 checksummed input files**, totaling **73.43 MiB** of payload. It contains no raw split Parquet, test data, checkpoints or duplicate topology. Artifact checksums are protection against accidental transfer corruption, not an authenticity signature.

Local Phase 7E.1 validation preparation took **3.976 s** and peaked at **666,894,336 bytes RSS**. These are local preprocessing measurements, not GPU training results. The exact manifest and file hashes are in `artifacts/hgnn/validation/manifest.json` and `artifacts/hgnn/kaggle_bundle/bundle_manifest.json` (DVC outputs outside Git). Subsequent Kaggle observations are recorded in [Phase 7E.2 CUDA verification](phase_7e2_cuda_verification.md).

A separate **32-training-seed / 128-validation-row, one-epoch CPU entry-point smoke** completed with expanded features and fanout 5: validation AP **0.04838**, runtime **2.95 s**, and peak process RSS **1,146,912,768 bytes**. These bounded figures verify interface execution only. An attempted 16-seed smoke contained no positive training label; the entry point now rejects a selected window without both classes before scoring. Checkpoint export and local MLflow import preserved the source run ID across a **16,158,945-byte** ZIP.

A separate bounded CPU recovery check resumed the same 32/128 setting from epoch 1 to epoch 2, preserving both history records and the best epoch 1 checkpoint. Bounded GPU recovery was subsequently observed in Phase 7E.2.

## Exact Kaggle setup

1. Review and commit Phase 7E.1 on `feature/phase-7-hgnn-development`. Use that **40-character reviewed commit SHA** in the notebook's `PINNED_COMMIT`. No uncommitted source can be pinned remotely.
2. Run `OMP_NUM_THREADS=1 uv run --no-sync dvc repro hgnn_remote_bundle` locally. Verify `uv run --no-sync dvc status` is clean and `verify_remote_bundle(Path("artifacts/hgnn/kaggle_bundle"))` succeeds.
3. Create a **private** Kaggle dataset from the **contents** of `artifacts/hgnn/kaggle_bundle/`. Keep its directory tree intact. Attach it to a Kaggle notebook; set `KAGGLE_BUNDLE` to the mounted root containing `bundle_manifest.json`. Do not upload raw splits, internal-test data, Kaggle-test data or DVC cache.
4. Select an NVIDIA T4 or L4 if offered, enable Internet for source/dependency installation, and run `notebooks/hgnn/05_kaggle_training.ipynb` in order. The notebook checks out the pinned commit into `/kaggle/working/fraud-detection` and installs in its isolated `.venv`. If the repository is private, provide checkout access through a Kaggle Secret; do not paste a token into the notebook:

   ```bash
   python -m pip install uv==0.13.15
   uv python install 3.11
   uv sync --locked --no-dev --python 3.11 \
     --group ingestion --group training --group feature-engineering \
     --group xgboost-cpu --group eda
   ```

5. Verify all 50 bundle checksums, graph schema, six/ten-feature dimensions and all validation rows before GPU work. The loader requires the checked-in lock and recorded Python, NumPy, Polars, PyTorch and PyG versions. `ingestion` supplies the existing schema dependencies; `eda` supplies the locked Matplotlib import reached by the training module. The `xgboost-cpu` group supplies locked MLflow and also installs unused XGBoost/Optuna packages. No new dependency or local ARM64 environment change is introduced.
6. Run `nvidia-smi` and the notebook's PyTorch CUDA allocation **and backward** check. The current lock resolves PyTorch **2.15.0** with Linux **CUDA 13** packages and PyG **2.8.1**. A Tesla T4 backward check passed in the Phase 7E.2 run, but recheck each Kaggle device and image; device visibility alone is insufficient. PyTorch's [official install guide](https://pytorch.org/get-started/locally/) and [Kaggle GPU image repository](https://github.com/Kaggle/docker-python) describe their changing environments. A [Kaggle P100 compatibility issue](https://github.com/Kaggle/docker-python/issues/1546) illustrates why a real backward check is required.
7. Run the bounded 64-seed/128-validation-row GPU smoke. Review finite gradients, validation AP, checkpoint and local MLflow run. Only then opt into the notebook's batch-size/fanout benchmark; it does not train. Full-data training and recovery cells remain disabled until explicitly enabled after resource review.
8. After a completed remote run, export `best.pt`, `latest.pt`, history, summary and provenance with `export_experiment`. Download the ZIP from Kaggle output. `import_to_mlflow` verifies every file, records the original remote run ID and bundle hash, then logs the imported artifacts to a local MLflow experiment. The private bundle and export are separate.

## Reusable entry point

The explicit command below is a **bounded smoke example**, not full training:

```bash
OMP_NUM_THREADS=1 .venv/bin/python -m fraud_detection.models.hgnn_remote_training \
  --bundle /kaggle/input/hgnn-phase7e1-bundle \
  --output /kaggle/working/hgnn_experiments/smoke \
  --feature-variant expanded --fanout-profile fanout_5 \
  --device cuda --batch-size 16 --epochs 1 \
  --max-training-seeds 64 --max-validation-rows 128
```

Omit both `--max-*` limits only for an approved full-data run. `--resume` requires the same bundle fingerprint, seed set and stable configuration; the epoch budget may increase. Graph storage, temporal indices and sampling stay on CPU; only each disconnected PyG mini-batch moves to CUDA. Natural validation prevalence and frozen training vocabularies are preserved. The `initial` and `expanded` variants remain experimental choices.

Use `--settings /kaggle/working/experiment-settings.json` to override any other existing training setting (for example loss, seed policy, weight decay or clipping) through the checked-in validator. Explicit CLI flags for feature variant, fanout, device, batch size, epochs and learning rate take precedence. Keep the JSON and resulting configuration with the exported experiment. Invalid combinations such as balanced seeds with loss weighting are rejected.

## Limitations and open decisions

- Phase 7E.2 observed CUDA backward, bounded GPU smoke, bounded checkpoint recovery, single-pass batch/fanout benchmarks and verified remote experiment export/local MLflow import. Full-data resource behavior and training remain unverified.
- Training/validation feature availability for real-time serving remains conditional; this preparation does not approve those features or close any of the **15 open model risks**.
- Checksum verification detects accidental changes but does not prove source authenticity. Keep the Kaggle dataset private and pin the source commit.
- Full training, Optuna, adversarial training and held-out evaluation remain outside this phase.
