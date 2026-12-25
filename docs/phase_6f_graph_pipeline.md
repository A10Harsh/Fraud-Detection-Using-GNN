# Phase 6F — portable graph pipeline

The [executed notebook](../notebooks/graph/06_graph_pipeline_summary.ipynb) explains serialization, DVC lineage, loading and remote preparation. Phase 6F keeps the Phase 6B–6E graph contracts and all 15 model risks open. The full graph is a **structural** training artifact; use Phase 6E seed-specific retrieval for historical context and validate actual model propagation later.

## Portable bundle

`fraud_detection.graph.serialization` writes `artifacts/graph/portable/manifest.json`. Its 32 entries reference existing files, totaling **73,247,444 bytes**. They comprise transaction metadata, separate training labels, 14 typed vocabularies, two transaction feature matrices and 14 forward edge arrays. Reverse edges, edge times and the temporal index are reconstructed; no duplicate PyG object, reverse arrays or offset array is copied into the bundle. The loader verifies SHA-256, schema version, chronological ID/index alignment, six- and ten-feature order and dimensions, vocabulary order, typed bounds and reverse-edge consistency before building CPU `HeteroData`. Both views share edge tensors in memory. Labels are returned separately.

The manifest records train, node, edge and lock fingerprints plus Python, NumPy, Polars, PyTorch and PyG versions. It lists no raw data or internal/Kaggle test files. For a Kaggle/Colab transfer, copy only the relative paths in `files` while preserving their directory layout, plus this repository's source, `pyproject.toml` and the matching `uv.lock`. Install the locked `ingestion`, `feature-engineering` and `training` groups in a compatible Python 3.11 environment, then call `load_portable_views(root)`. The returned CPU graph may be moved to CUDA by the training caller. Keep training vocabularies frozen and process validation by chronological timestamp batch. No upload or remote storage is configured.

## DVC lineage and measured reproduction

`dvc.yaml` now contains `graph_nodes`, `graph_edges`, `graph_analytics`, `graph_temporal` and `graph_portable`. The node stage lists its actual feature files and source modules instead of the entire graph package. The new stages depend on the verified graph artifacts and precise source files. Analytics and temporal summaries and the portable manifest are deterministic DVC outputs; machine-dependent run JSON files remain outside DVC outputs. The graph branch was reproduced with `dvc repro --single-item` so upstream ingestion, split, feature and XGBoost stages were not run.

| Stage | Runtime | Peak process RSS | Deterministic output |
|---|---:|---:|---:|
| Nodes | 1.644 s | 335,675,392 B | 3,231,836 B node directory |
| Edges | 3.981 s | 447,725,568 B | 67,634,522 B edge directory |
| Analytics | 0.488 s | 603,045,888 B | 65,381 B summary |
| Temporal | 2.651 s | 583,204,864 B | training/validation summary |
| Portable | 0.727 s | 774,176,768 B | 9,419 B manifest; 32 files reference 73,247,444 B |

The pre/post SHA-256 values of the two HGNN matrices, XGBoost model and metrics, node and edge manifests, analytics summary and temporal summary were identical. A clean DVC dry run skipped all five stages. Temporary source-edit probes selected only `graph_portable` for `serialization.py`, only `graph_analytics` for `analytics.py`, and `graph_temporal` plus `graph_portable` for `temporal.py`; each file was restored. These checks verify selective invalidation without changing outputs. The lockfile is updated only for the graph stages.

## CPU CI and remaining limits

The existing Ubuntu workflow now installs the locked training group and runs explicit, synthetic graph construction, serialization, temporal and DVC-lineage tests before the full data-free suite. Tests run on CPU. A macOS mixed PyTorch/XGBoost process was observed to segment-fault during local checks; `OMP_NUM_THREADS=1` prevented that observed failure and is set for CI tests. The root cause and behavior on every host remain unverified. Hosted CI has not run for these uncommitted edits.

The portable manifest is a reference list, not an uploaded archive. It does not include validation feature matrices or authorize training on the full structural graph. Remote CUDA compatibility, actual HGNN layerwise leakage, bounded sampling, model accuracy and serving parity remain to be verified in later phases. Owner-wide pytest, Ruff, pre-commit and DVC checks remain pending under AGENTS.md.
