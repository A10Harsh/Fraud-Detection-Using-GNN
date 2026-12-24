# Phase 6D — training graph structural diagnostics

Phase 6D analyzes the committed [Phase 6C structural graph](phase_6c_edge_assembly.md) using only its verified training artifacts and the separate Phase 6B training labels. The executed [analytics notebook](../notebooks/graph/04_graph_analytics.ipynb) explains degree, density, weak connectivity, retrospective lift and two-hop expansion with a synthetic example before showing actual aggregates. No graph topology, feature, sampler or model was changed.

## Methods and artifacts

`fraud_detection.graph.analytics` computes transaction and typed-entity degrees from the 14 saved forward arrays; reverse edges represent the same associations and are not counted twice. Relation density is $E_e/(N_{txn}N_e)$. SciPy sparse weak components use one orientation of each association and include isolated nodes. Two-hop walk volume is $\sum_e\sum_v d_e(v)(d_e(v)-1)$, an ordered walk count before deduplication or time filtering.

Fraud prevalence and lift use **training labels only** and are retrospective. A typed entity neighborhood must have at least **200** transactions to appear in the high-lift screen, reusing the existing Phase 3B descriptive support floor. The report also records fraud-link concentration among each type's top 1% of entities by fraud-link count. Entity indices, rather than raw source tokens, identify diagnostic patterns. These summaries cannot establish prediction-time eligibility or verified identities.

The ignored deterministic `artifacts/graph/analytics/summary.json` records source manifest, label and analysis-code SHA-256 hashes, dependency versions, degree histograms and percentiles, components, relation densities, supported lift patterns and hub diagnostics. Machine-dependent runtime and RSS are separate in ignored `artifacts/graph/analytics_run.json`. Repeating the production analysis gave the same summary SHA-256: `92bcb205f80a9f6a59c6991a757bd1d40429b5e339e0fe4458032966e74768b7`.

## Observed training results

| Measure | Result |
|---|---:|
| Transaction / typed entity nodes | 413,378 / 15,196 |
| Forward / directed edges | 4,019,931 / 8,039,862 |
| Training fraud prevalence | 14,538 / 413,378 = 3.5169% |
| Transaction degree mean / median / max | 9.725 / 9 / 14 |
| Entity degree mean / median / max | 264.539 / 4 / 363,155 |
| Fraud vs legitimate transaction mean degree | 10.342 vs 9.702 |
| Isolates / weak components | 0 / 1 |
| Largest component coverage | 100% of 428,574 nodes |
| Ordered two-hop walks before filtering | 563,912,023,864 |
| Analysis runtime / peak process RSS | 0.463 s / 575.3 MiB |
| Summary size | 65,381 bytes |

The largest `card3` entity touches 363,155 transactions, or 88.0% of that relation's edges. One `addr2` entity touches 362,242 transactions, or 99.0% of its relation. A supported `card1` neighborhood (typed index 12179) has 678 transactions, 262 fraud labels and retrospective lift 10.99 against training prevalence; this is a **hypothesis for controlled temporal investigation**, not a scoring feature or fraud rule. The top 1% of `card3` entities account for 98.1% of that type's fraud-linked edges, heavily influenced by broad hubs.

## Model risk boundary

One connected component and very large two-hop walk volume reflect shared codes and low-cardinality hubs, not confirmed people or fraud rings. Full expansion can cause neighborhood explosion and information dilution; the ordered walk count averages about 1.36 million per transaction but overcounts repeated and time-ineligible paths. Later experiments should measure seed-specific causal relation fanouts, hub-aware normalization or attention, and relation ablations before selecting any sampling or hub-management threshold. No edge is removed here. Training-label lift, connectivity and degree from the complete graph must never be treated as point-in-time model inputs. All 15 model risks remain open.
