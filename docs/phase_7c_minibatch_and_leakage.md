# Phase 7C — mini-batches and model-level leakage checks

The [executed notebook](../notebooks/hgnn/03_minibatch_and_leakage.ipynb) explains disconnected PyG seed views, typed global embedding IDs, temporal replay and fixed-weight logit invariance. `fraud_detection.models.minibatch` samples each Phase 7A seed independently, gathers aligned six- or ten-feature rows and makes a PyG `Batch`. `SeedBatch` holds seed row indices, global references, component references and optional **seed-only** labels outside the message-passing graph. Training iteration supports configurable batch size; the sampler retains relation-specific fanouts. Validation batches remain uncommitted until the caller scores every tied seed.

## Component-safe aggregation

PyG `SAGEConv` applies its root transform to every destination of an active relation, including destinations with no matching edge. Directly averaging relation outputs across a PyG batch therefore changed a seed's logit when another component introduced an additional relation. Phase 7C keeps all 28 relation-specific `SAGEConv` modules in each `HeteroConv`, requests stacked outputs with `aggr=None`, masks relations absent from each component and applies the configured mean or sum within that component. This preserves Phase 7B's unbatched computation. The HGNN validates PyG component pointers, local edge bounds and exact reverse edges; it rejects cross-component edges even when they point to the same global entity ID. Local graph nodes stay separate, while typed embedding-table rows may be shared.

Synthetic tests cover disconnected components, duplicate global IDs, missing relations, empty seed neighborhoods, six/ten-feature alignment, seed-only binary labels, finite gradients, tied/future exclusion, added future rows, validation replay and batch reordering. Fixed-weight evaluation logits agree for a seed alone and in batches within `atol=1e-6`, `rtol=1e-5`. A synthetic frozen-transform test applies existing training-fitted feature parameters to a validation row and rejects validation fitting. The batch builder consumes aligned feature rows; a future training pipeline must supply and attest their frozen-transform provenance. Validation entity vocabularies remain the immutable training-only mappings.

## Measured training-only CPU diagnostics

The local-only ignored deterministic summary (`artifacts/hgnn/minibatch/summary.json`, not distributed) uses chronologically dispersed training seeds, six-feature inputs, the **unselected** fanout-5 profile and two hops. It is 9,534 bytes with SHA-256 `2a410d62ee91544df9c1cc2751313996ce46ed17770885c87c6d1c3b2cd0d440`; a fresh notebook run reproduced the same hash. Volatile timing, maximum logit difference and cumulative process peak RSS are separate in `artifacts/hgnn/minibatch/run.json`.

| Seeds | Transaction nodes | Entity nodes | Directed edges | Batch forward + backward | Independent forward + backward | Process peak after batch |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 1,556 | 4,297 | 32,344 | 0.0329 s | 0.2662 s | 915.8 MiB |
| 64 | 3,014 | 8,505 | 62,242 | 0.0506 s | 0.5267 s | 970.1 MiB |
| 128 | 6,349 | 17,644 | 131,610 | 0.0946 s | 1.0650 s | 1,086.1 MiB |
| 256 | 12,526 | 35,244 | 260,896 | 0.1895 s | 2.1147 s | 1,270.2 MiB |

The largest batched-versus-independent logit difference was `1.19e-7`. Batch construction took 0.0517, 0.0977, 0.1943 and 0.4695 seconds respectively; the full diagnostic notebook call took 7.504 seconds. These are one local Apple Silicon CPU run with evaluation-mode weights and a logit-sum backward plumbing check, not training throughput or model quality. `ru_maxrss` is cumulative for the process and includes portable loading, imports and previous sizes. Four-hop neighborhoods, training-mode dropout, optimizer state, natural/balanced seed policies and CUDA may change compute and memory substantially. No batch size or fanout is selected. All 15 model risks remain open.
