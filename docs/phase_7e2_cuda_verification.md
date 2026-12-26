# Phase 7E.2 — Kaggle CUDA verification

## Evidence and scope

The user-provided executed `hgnn-training (1).ipynb` is the source of **observed Kaggle results** below (SHA-256 `f654e2c903352cc3990f145d9dc0a95bd8dc3131d8bd29f2eb268c007efc179c`). It checked out pinned commit `2a25f5ad27b1582072c68b7af25eed1b18daf330`, loaded the private bundle (51 physical files: 50 declared inputs plus its manifest), and verified 413,378 training nodes, 88,581 validation rows and feature widths six and ten. The attached notebook includes troubleshooting reruns with nonsequential execution counts; these outputs are evidence from that session, not a fresh end-to-end reproduction of the updated source notebook.

The `uv sync --locked` troubleshooting command added the existing `ingestion` and `eda` groups alongside `training`, `feature-engineering` and `xgboost-cpu`. A missing `matplotlib` import led to `eda`; the lock already contained Matplotlib 3.11.2. No dependency version or lockfile changed. The source notebook and [setup guide](phase_7e1_kaggle_preparation.md) now use all five groups.

The Kaggle session reported two Tesla T4 GPUs, NVIDIA driver **580.178.04**, `nvidia-smi` CUDA **13.0**, and locked PyTorch **2.15.0+cu132** (`torch.version.cuda` **13.2**). The compiled architecture list included `sm_75`; a CUDA tensor reduction and backward pass produced finite gradients. The notebook used default `cuda`, so its model work ran on one T4; no two-GPU scaling result was measured.

## Bounded GPU smoke and checkpoint recovery

| Run | Training seeds | Validation rows | Features | Fanout | Epochs | Best validation AP | Runtime | Peak process RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CUDA smoke | 64 | 128 | 10 | 5 | 1 | 0.03806352158509288 | 17.315631685 s | 2,339,196,928 B |
| CUDA resume with temporary patch | 64 | 128 | 10 | 5 | 2 | 0.042534405331015504 | 13.615520391 s | 2,329,280,512 B |
| CUDA resume from permanent source | 64 | 128 | 10 | 5 | 2 | 0.042534405331015504 | 13.371718395 s | 2,329,464,832 B |

The smoke selected best epoch 1 (MLflow run `76b48b7a731a4459bf5583cbddf28820`). After a temporary Kaggle-only source patch, `--resume` continued the same bounded run to epoch 2 and selected best epoch 2 (MLflow run `ee365029ef104c7d80961a663b8d9965`). A later exported run from clean commit `f6a63d6a65046dece2ea846997de91028754af56` recorded bounded epoch-2 recovery with the permanent fix (source MLflow run `40d3bab1e7fe4e3eb55d8d4b3a2de6e1`). These AP values are **small-prefix interface checks**, not full-data performance, hyperparameter comparisons or model-selection evidence. Process RSS is distinct from GPU allocated memory.

The recovery failure was caused by `torch.load(..., map_location=device)` moving saved CUDA RNG byte tensors onto CUDA before `torch.cuda.set_rng_state_all`, which expects CPU byte tensors. The permanent source fix calls `.cpu()` on each saved state in original device order immediately before restoration. It preserves checkpoint schema version 1, RNG bytes, model/optimizer/scheduler state, and fingerprint validation. The updated source notebook contains no Kaggle-only patch. CPU-executable regression tests simulate mapped CUDA RNG tensors and verify byte/order preservation and provenance rejection. The clean-commit exported run above provides subsequent remote recovery evidence for the permanent fix; its checkpoint contents were verified locally as described below.

## Twelve forward/backward benchmark observations

The attached notebook sampled deterministic, evenly spaced training references with the proposed fanouts, built disconnected two-hop batches, moved each batch to `cuda`, ran a training-mode forward/backward pass, and did **no optimizer step**. It reported `torch.cuda.max_memory_allocated()` after resetting the peak for each combination.

| Fanout | Batch | Sampled nodes | Directed edges | Time (s) | Peak GPU allocated (B) |
|---:|---:|---:|---:|---:|---:|
| 5 | 32 | 5,853 | 32,344 | 0.662 | 43,671,040 |
| 5 | 64 | 11,519 | 62,242 | 0.356 | 75,067,904 |
| 5 | 128 | 23,993 | 131,610 | 0.650 | 153,779,200 |
| 5 | 256 | 47,770 | 260,896 | 1.455 | 302,513,152 |
| 10 | 32 | 9,857 | 63,762 | 0.258 | 72,196,608 |
| 10 | 64 | 18,941 | 122,532 | 0.432 | 137,011,712 |
| 10 | 128 | 39,711 | 259,052 | 0.803 | 282,690,560 |
| 10 | 256 | 78,710 | 512,914 | 1.556 | 542,267,904 |
| 20 | 32 | 16,280 | 126,436 | 0.349 | 131,571,712 |
| 20 | 64 | 31,408 | 241,630 | 0.587 | 247,420,928 |
| 20 | 128 | 66,052 | 511,672 | 1.160 | 515,889,152 |
| 20 | 256 | 130,664 | 1,010,638 | 2.490 | 1,009,639,424 |

These are **single passes**, without repeats, warm-up control, optimizer state/step, validation, full epochs or end-to-end data loading. The first 32-seed run took longer than some larger runs, so timing does not support ranking fanouts or batch sizes. `max_memory_allocated` is PyTorch allocator memory, not total device usage; both figures depend on the selected seeds and this T4 environment. The 20/256 case reached more than one million directed edges and about 1.01 GB peak allocation, illustrating potential neighborhood growth without establishing a safe full-training size. No final fanout or batch size was selected.

## Permanent recovery export and local MLflow import

The supplied `hgnn_smoke_experiment_export.zip` has SHA-256 `b2da772e66667b8be599624231de3a56d1f3471754b659ae2192431ddb8ac50e` and passed ZIP integrity and exact-member checks. Its manifest source run ID is `40d3bab1e7fe4e3eb55d8d4b3a2de6e1`; provenance records Git commit `f6a63d6a65046dece2ea846997de91028754af56` with a clean source tree. The bundle manifest hash `1f3951816b5b02708298ee4b972eb32045e4bd9f05e78cedd22f22162629564c` matches the local portable input bundle. All five payload sizes and SHA-256 checksums passed:

| Payload | Bytes | SHA-256 |
|---|---:|---|
| `best.pt` | 16,596,205 | `fe094987ebf121e2b3cd37177dfd23e2a37830e3dfcdbbf1d1e280092292dde3` |
| `latest.pt` | 16,598,347 | `4329b33ebde05eb3fb36a48c6ea594d553a309a29d62db5508d7c08e9e8ee280` |
| `history.json` | 2,414 | `9b86c81db841d7b8194b25f942ffe048e411fd1a3b48511570f528c0e6bca7f0` |
| `summary.json` | 266 | `6a3b37ac6a6b3415a176e501dc84acea5e5f1860a5fa645046d85cec76329150` |
| `provenance.json` | 1,296 | `2438ae99e39fe64856563cf29829286cfb1d22c6f1a9c41b759c8b5109b8e8a0` |

The imported history contains epochs **1 and 2**, with validation AP **0.03806352158509288** and **0.042534405331015504**. The summary selects best epoch **2** and AP **0.042534405331015504**. Both checkpoints load on local CPU with schema version 1, epoch 2, matching fingerprints, model/optimizer/scheduler state and two CPU-readable CUDA RNG byte states.

`import_to_mlflow` placed generated files in ignored `models/hgnn/phase7e2_transfer/` and created local MLflow run `77e3433937ba4094bcdaff68de9c739f`. The imported run retains the source run ID, Git commit, bundle hash and split hashes as tags; it records the configuration, summary metrics and per-epoch train/validation metrics (validation AP at steps 1 and 2). MLflow listed all five payloads plus `export_manifest.json`; each downloaded payload matched its manifest checksum. The local MLflow run ID is new by design, with the Kaggle run ID preserved in provenance and tags.

## Pending verification and unchanged controls

- The original attached notebook's full-training and MLflow export/import cells had no execution outputs. The later supplied ZIP verifies a separate bounded remote export and local import; full-training export remains untested.
- The original notebook's recovery used a temporary patch. The later clean-commit archive records equivalent permanent-source recovery and retains the source Git and MLflow identifiers.
- The source notebook retains `RUN_FULL_TRAINING = False`, `RESUME_FULL_TRAINING = False`, and opt-in bounded recovery/benchmark guards. Full training and Optuna did not run.
- Model architecture, strict-prior temporal sampling, frozen training vocabularies, held-out data access policy, locked dependency versions and all **15 open model risks** remain unchanged.
