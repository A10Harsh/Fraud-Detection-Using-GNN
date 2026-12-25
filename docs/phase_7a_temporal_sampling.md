# Phase 7A — bounded temporal neighbor sampling

Phase 7A adds a label-independent sampler over the verified Phase 6E time-sorted adjacency and the Phase 6F portable graph bundle. The [executed notebook](../notebooks/hgnn/01_temporal_neighbor_sampling.ipynb) explains the mathematics, synthetic leakage checks and training-only diagnostics. No HGNN layer, model training, relation removal or selected fanout is introduced.

## Contract

`TemporalNeighborSampler` retains every known first-hop entity association of a seed (at most 14 in the Phase 6A schema). For each typed entity expansion it binary-searches the raw `TransactionDT` cutoff, then draws at most the configured fanout from the strictly earlier CSR range without replacement. Floyd's method uses memory proportional to the draw size, not the hub degree. A hash of base seed, seed reference, hop, relation and entity index creates an independent random stream; batch order and later transactions cannot change an earlier seed's draw. Validation replay samples committed earlier history only and keeps missing and unseen values unconnected. Local graphs preserve typed global entity indices and exact reverse edges.

`configs/hgnn/temporal_sampling.yaml` contains **unselected** diagnostic proposals of 5, 10 and 20 neighbors per typed expansion. Optional per-relation overrides are validated against all 14 entity types. The final local graph closes observable associations among selected transactions; its directed edge count can exceed a per-expansion fanout. This bounds the selected node set but does not certify future HGNN layerwise message flow.

## Training-only measurements

The ignored deterministic summary is `artifacts/hgnn/sampling/summary.json`; volatile runtime and peak RSS are separate in `run.json`. Five fixed training positions span the chronological row order: 0, 103,344, 206,689, 310,033 and 413,377. They are diagnostic coverage points, not a training sampler or population estimate. The 62,021-byte summary reproduced identically with SHA-256 `089700eb2a48872d1587ced591a21c0d9b663733cd8eee645cc15e1d1cae837a`. One local run took 2.342 seconds and reached 882,606,080 bytes peak process RSS, including portable PyG loading.

| Final training seed | Unrestricted two-hop | Fanout 5 | Fanout 10 | Fanout 20 |
|---|---:|---:|---:|---:|
| Distinct historical transactions | 402,340 | 45 | 90 | 180 |
| Directed local edges | full view not materialized | 912 | 1,826 | 3,674 |
| Four-hop historical transactions | full view not materialized | 649 | 2,067 | 6,053 |

At the final seed, the largest `card3` and `addr2` entities still have 363,154 and 362,241 strictly earlier neighbors; `card6`, `card4` and `card5` have 303,147, 270,077 and 207,523. A 20-neighbor draw touches only a tiny portion of any one of these hub histories, but many typed expansions and four-hop traversal still grow the local graph. The summary records per-relation eligible and selected walks, neighborhood and edge percentiles, and two-hop unique coverage; `run.json` records timing by profile and hop count. These are compute diagnostics, not evidence of model quality or production suitability.

Unrestricted timing measures counts without building a full local graph, while bounded timing includes local graph assembly. Their elapsed times are not a like-for-like speedup comparison.

Synthetic tests cover full-scan reference equivalence, fanout bounds, no replacement, tied/future exclusion, future invariance, reverse edges, seed isolation, frozen validation vocabularies, missing/unseen states and direct range sampling. Future HGNN work must validate actual layerwise propagation, compare natural and balanced seed policies, benchmark CUDA, assess model accuracy and choose fanouts on development evidence. All 15 model risks remain open.
