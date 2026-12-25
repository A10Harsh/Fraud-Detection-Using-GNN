# Phase 6E — temporal graph validation

Phase 6E adds seed-specific temporal retrieval over the verified, immutable Phase 6B/6C training artifacts. The [executed notebook](../notebooks/graph/05_temporal_validation.ipynb) starts with synthetic examples and reports authorized training/validation diagnostics. The full Phase 6C structure remains an artifact, never a leakage-safe message-passing graph.

## Contract and implementation

- `TemporalGraphIndex` builds per-entity CSR adjacency ordered by raw `TransactionDT`. Each lookup binary-searches the first timestamp at or after the seed. The seed's currently observable known entity associations are retained; every other transaction introduced at any hop must have an offset strictly below the seed.
- A local neighborhood puts its seed at transaction index zero and provides 14 typed forward and 14 exact reverse `int64` edge arrays when loaded from the full architecture. Each seed gets independent local indices, suitable for future disjoint PyG mini-batches. The original edge arrays are not mutated.
- `TemporalValidationReplay` freezes the Phase 6B training vocabularies. It distinguishes known, missing and unseen values. Missing/unseen values create no shared entity edge. Equal-offset validation transactions are scored before the entire timestamp batch is published to historical adjacency.
- Only the approved validation split's ID, raw offset and entity source columns are read. Split, node and edge checksums are verified. Fraud labels remain outside lookup and neighborhood construction. The six- and ten-feature train contracts are verified by the existing node manifest; validation feature preparation and model-level checks are deferred.
- `two_hop_counts` computes candidate walks and unique eligible transaction counts on demand. It does not materialize all pairs. No fanout, hub cutoff, edge removal or sampling policy was selected.

## Measured structural diagnostics

The deterministic summary is `artifacts/graph/temporal/summary.json`, with runtime and peak RSS in a separate `run.json`. Both are ignored by Git. The run covered 413,378 training transactions and replayed 88,581 validation transactions across 86,545 raw-offset batches, including 1,999 tied batches. Validation lookups counted 828,038 known, 410,796 missing and 1,300 unseen typed values. A standalone repeat took 2.628 seconds and reached 594,444,288 bytes peak RSS on the local machine; runtime and memory vary. Two repeat summaries had the same SHA-256: `ff8b6d05a9a73a325123817f8e09b986524bddf2584f96fc8a407e70c5cf292b`.

At the first sampled training seed, 855,683 static candidate walks shrink to zero eligible historical walks. At the last sampled seed, 1,390,037 static walks yield 1,390,028 eligible walks and 402,340 distinct historical transactions. Thus strict temporal filtering prevents future leakage but does not solve hub-induced neighborhood explosion. The Phase 6D hub findings remain relevant; shared codes do not prove identity or fraud rings.

Synthetic tests compare optimized retrieval with a full-scan reference and check future changes, tied timestamps, four-hop paths, independent seed views, frozen vocabularies and row-shuffle invariance. These establish **structural** eligibility. Actual HGNN/AGAEP-HGNN layerwise propagation, entity embedding updates, feature availability, learned state, label isolation and mini-batch behavior need separate model-level leakage tests before training. All 15 model risks remain open.
