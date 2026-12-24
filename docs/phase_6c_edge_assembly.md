# Phase 6C — typed edges and structural PyG assembly

Phase 6C uses the [Phase 6A architecture](phase_6a_graph_architecture.md) and [Phase 6B train-only nodes](phase_6b_node_construction.md). The executed [edge notebook](../notebooks/graph/03_edge_construction.ipynb) explains adjacency, reverse edges, two-hop paths and temporal leakage. This is a structural training artifact, not a safe graph for historical prediction or production serving.

## Construction and PyG contract

`fraud_detection.graph.edges` maps each nonmissing training association to one `(transaction index, typed entity index)` pair. Its forward `edge_index` is deterministic, sorted by transaction index, `int64`, and shaped `(2, E)`. A missing association creates no edge; an unseen value in the supposedly training-fitted vocabulary fails construction. The validator rejects duplicate transaction associations, invalid bounds, shapes and dtypes. Each reverse relation swaps the rows in exactly the same column order. No self-loops, extra relation types or hub removal are introduced.

`fraud_detection.graph.edge_pipeline` verifies the Phase 6B manifest and source training order, then writes **14 forward arrays** plus one transaction-offset array under ignored `artifacts/graph/edges/`. Its manifest records relation counts, source and environment fingerprints, file SHA-256 hashes, and the point-in-time policy. Reverse files are unnecessary because reverse tensors are derived from the verified forward arrays. A repeat build reproduced the identical manifest SHA-256 `68985f4c33cbe54ffc2fa897c92052d38ea694af116d4b2cbf6ce5daf14efce5`.

`fraud_detection.graph.assembly` loads the verified arrays into PyTorch Geometric `HeteroData`. Both initial (six `Float32` transaction features) and expanded (ten `Float32` features) views have 15 node types and 28 directed relation types. Their edge tensors are shared in memory. Entity stores carry local `node_index` tensors for future learnable embeddings. `TransactionID` and raw `TransactionDT` remain metadata; labels are returned as a separate tensor and never placed in either graph. The existing locked training dependency group installed PyTorch 2.15.0 and PyG 2.8.1 on Apple Silicon ARM64 CPU; no new package or lockfile change was needed.

| Measured training build | Result |
|---|---:|
| Transaction nodes / typed entity nodes | 413,378 / 15,196 |
| Forward edges / reverse edges | 4,019,931 / 4,019,931 |
| Stored edge artifacts | 67,634,522 bytes (64.5 MiB) |
| Edge build runtime / process peak RSS | 4.011 s / 435.0 MiB |
| Notebook graph assembly runtime / process peak RSS | 1.025 s / 871.8 MiB |

Runtime and process RSS are machine-dependent. The notebook RSS includes PyTorch, plotting and prior cells; it is not incremental graph allocation. Relation-level counts are in the manifest and notebook. No comprehensive degree, hub, connectivity or label analysis was performed.

## Temporal and validation boundary

Both directions carry the source transaction's raw offset as `edge_time`; transaction nodes carry `transaction_dt`. A full bidirectional graph can pass a future or tied transaction's state through a shared entity in two hops. The graph is explicitly marked `full_training_structure_only`. Later seed-specific sampling and learned-state controls must enforce strictly earlier context at **every hop** and score tied offsets before updates. The structural validator checks types, dimensions, bounds, labels, reverse equality and time correspondence; it does not certify causal message passing.

Phase 6C adds no DVC stage, model, threshold or feature approval. The ignored edge artifacts are manually reproducible via `uv run --no-sync python -m fraud_detection.graph.edge_pipeline`; the existing DVC pipeline remains unchanged. All 15 model risks remain open.
