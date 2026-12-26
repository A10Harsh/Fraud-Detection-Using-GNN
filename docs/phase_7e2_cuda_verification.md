# Phase 7E.2 — Kaggle CUDA verification

## Evidence and scope

The user-provided executed `hgnn-training (1).ipynb` is the source of **observed Kaggle results** below (SHA-256 `f654e2c903352cc3990f145d9dc0a95bd8dc3131d8bd29f2eb268c007efc179c`). It checked out pinned commit `2a25f5ad27b1582072c68b7af25eed1b18daf330`, loaded the private bundle (51 physical files: 50 declared inputs plus its manifest), and verified 413,378 training nodes, 88,581 validation rows and feature widths six and ten. The attached notebook includes troubleshooting reruns with nonsequential execution counts; these outputs are evidence from that session, not a fresh end-to-end reproduction of the updated source notebook.

The `uv sync --locked` troubleshooting command added the existing `ingestion` and `eda` groups alongside `training`, `feature-engineering` and `xgboost-cpu`. A missing `matplotlib` import led to `eda`; the lock already contained Matplotlib 3.11.2. No dependency version or lockfile changed. The source notebook and [setup guide](phase_7e1_kaggle_preparation.md) now use all five groups.

The Kaggle session reported two Tesla T4 GPUs, NVIDIA driver **580.178.04**, `nvidia-smi` CUDA **13.0**, and locked PyTorch **2.15.0+cu132** (`torch.version.cuda` **13.2**). The compiled architecture list included `sm_75`; a CUDA tensor reduction and backward pass produced finite gradients. The notebook used default `cuda`, so its model work ran on one T4; no two-GPU scaling result was measured.

## Bounded GPU smoke and checkpoint recovery

| Run | Training seeds | Validation rows | Features | Fanout | Epochs | Best validation AP | Runtime | Peak process RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CUDA smoke | 64 | 128 | 10 | 5 | 1 | 0.03806352158509288 | 17.315631685 s | 2,339,196,928 B |
| CUDA resume | 64 | 128 | 10 | 5 | 2 | 0.042534405331015504 | 13.615520391 s | 2,329,280,512 B |

The smoke selected best epoch 1 (MLflow run `76b48b7a731a4459bf5583cbddf28820`). After a temporary Kaggle-only source patch, `--resume` continued the same bounded run to epoch 2 and selected best epoch 2 (MLflow run `ee365029ef104c7d80961a663b8d9965`). These AP values are **small-prefix interface checks**, not full-data performance, hyperparameter comparisons or model-selection evidence. Process RSS is distinct from GPU allocated memory.

The recovery failure was caused by `torch.load(..., map_location=device)` moving saved CUDA RNG byte tensors onto CUDA before `torch.cuda.set_rng_state_all`, which expects CPU byte tensors. The permanent source fix calls `.cpu()` on each saved state in original device order immediately before restoration. It preserves checkpoint schema version 1, RNG bytes, model/optimizer/scheduler state, and fingerprint validation. The updated source notebook contains no Kaggle-only patch. CPU-executable regression tests simulate mapped CUDA RNG tensors and verify byte/order preservation and provenance rejection. The permanent fix itself has **not yet been rerun on Kaggle**; the successful remote recovery used the equivalent temporary line.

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

## Pending verification and unchanged controls

- The attached notebook's full-training and MLflow export/import cells have no execution outputs. Remote export, download and local import with provenance remain pending. A separate Phase 7E.1 **local CPU** export/import check does not establish the remote transfer result.
- Recheck the permanent checkpoint fix on a pinned future commit in Kaggle before relying on remote recovery. The uploaded notebook used a temporary patch to demonstrate the exact change.
- The source notebook retains `RUN_FULL_TRAINING = False`, `RESUME_FULL_TRAINING = False`, and opt-in bounded recovery/benchmark guards. Full training and Optuna did not run.
- Model architecture, strict-prior temporal sampling, frozen training vocabularies, held-out data access policy, locked dependency versions and all **15 open model risks** remain unchanged.
