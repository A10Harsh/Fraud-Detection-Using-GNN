# Phase 6B — training-only node construction

Phase 6B turns the [Phase 6A schema](phase_6a_graph_architecture.md) into deterministic node indices. The executed [notebook](../notebooks/graph/02_node_construction.ipynb) explains the mathematics with synthetic examples and reports the actual training build. This is a conditional offline experiment, not production feature or model approval.

## Implemented contract

`fraud_detection.graph.nodes.index_transactions` requires unique IDs, binary labels, and training rows ordered by `(TransactionDT, TransactionID)`. It assigns contiguous zero-based `node_index` values. `transactions.parquet` holds the index, `TransactionID`, and `TransactionDT`; `labels.parquet` stores `isFraud` separately. Tied timestamps remain tied for later point-in-time graph rules. Index order alone does not permit tied rows to exchange information.

Each of the 14 entity sources is normalized with the existing Phase 4 `normalize_category` policy. Training-observed, nonmissing tokens are deduplicated, sorted lexicographically, and indexed from zero within their own node type. `(node_type, node_index)` is the entity key, so identical tokens in different columns remain distinct nodes. The frozen lookup returns a state, optional index and normalized token: known has an index, missing has neither, and unseen retains its token without an index. It neither uses XGBoost category indices nor creates shared missing/unseen nodes. No validation or held-out rows fit these vocabularies.

The existing six- and ten-column HGNN Parquet matrices are checked against the training ID alignment artifact, exact Phase 6A feature order, dimensions, row count, and SHA-256 provenance. AGAEP-HGNN aliases are checked against the same matrices. The node manifest references these unchanged matrices by path and checksum; row position equals transaction node index. `TransactionID`, `TransactionDT`, and `isFraud` are excluded from matrix columns.

## Artifacts and lineage

The `graph_nodes` DVC stage depends on the chronological training split, split manifest, graph and feature contracts, existing feature matrices, locked environment, and construction code. It outputs the ignored `artifacts/graph/nodes/` directory: 16 Parquet files (transaction mapping, separate labels, 14 typed vocabularies) and a manifest with input/output SHA-256 checksums, counts, sizes, feature references, and schema version. `verify_node_artifacts` checks readback, indices, vocabularies, and feature alignment. A separate ignored `artifacts/graph/node_run.json` records machine-dependent runtime and peak process RSS outside the deterministic DVC output.

| Measure | Verified training build |
|---|---:|
| Transaction nodes | 413,378 |
| Entity nodes across 14 types | 15,196 |
| `card1` vocabulary | 12,242 |
| `device` vocabulary | 1,546 |
| Node artifacts including manifest | 3,231,836 bytes (3.08 MiB) |
| DVC build runtime | 1.673 s |
| DVC build peak process RSS | 328,892,416 bytes (313.7 MiB) |

Full per-type cardinalities and missing counts are in the manifest and executed notebook. Runtime and RSS depend on hardware and process state; RSS is a process peak, not incremental node memory. The source train split hash is `877cbd85d82d30a954fe9ef3f438427e176509ae0bcd5105bb9bbd4619a5266c`.

## Remaining boundary

No edges, graph object, PyG dependency, entity embedding, graph EDA, or model training are part of Phase 6B. Phase 6C must enforce strictly earlier seed-specific graph context at every message-passing hop, including tied timestamps; later phases must resolve unseen inference behavior, high-degree hubs, and parameter-level temporal leakage. The 15 model risks remain open.
