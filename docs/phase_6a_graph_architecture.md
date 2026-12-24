# Phase 6A — heterogeneous graph architecture and entity contracts

Phase 6A defines and validates an **offline experimental contract**. It does not fit a vocabulary, assign node indices, create edges, build `HeteroData`, run graph EDA or train a graph model. The [Phase 4 feature contracts](phase_4a_feature_contracts.md) still control source eligibility; no graph source or vector is approved for production.

The executed [architecture notebook](../notebooks/graph/01_graph_architecture.ipynb) explains the mathematics, feature rationale, synthetic diagrams and validator behavior without reading transaction data.

## Typed schema

[`architecture.yaml`](../configs/graph/architecture.yaml) declares 14 independent entity namespaces. The `txn` type brings the total to **15 node types**. Each entity type has `("txn", "has_<type>", "<type>")` and `("<type>", "rev_has_<type>", "txn")`, giving **28 directed relation types**. These string triples match PyTorch Geometric `HeteroData` edge keys; no PyG dependency is needed to validate the contract on CPU.

| Node type | Source column | Ingestion type | Normalized token kind |
|---|---|---|---|
| `card1`, `card2`, `card3`, `card5` | same named column | Float64 integral code | `i:<integer>` |
| `card4`, `card6` | same named column | String | `s:<exact string>` |
| `addr1`, `addr2` | same named column | Float64 integral code | `i:<integer>` |
| `p_email`, `r_email` | `P_emaildomain`, `R_emaildomain` | String | `s:<exact string>` |
| `device`, `devtype` | `DeviceInfo`, `DeviceType` | String | `s:<exact string>` |
| `os`, `browser` | `id_30`, `id_31` | String | `s:<exact string>` |

Normalization reuses Phase 4's `normalize_category`: strings preserve case and whitespace; empty strings are missing. Float codes must be finite, integral and exactly representable within the existing limit; null and nonfinite codes are missing. A typed key is `(node_type, normalized_token)`, so equal raw values in different fields never share a node. The prior academic report has conflicting node/relation counts, including a 29-relation claim. Fourteen entity fields support 14 forward plus 14 reverse relations; Phase 6A does not invent an extra relation. Actual row counts, degree and connectivity remain Phase 6 graph implementation/EDA evidence.

## Vocabulary and features

The contract requires a **training-only** vocabulary for each entity type. Later fitting must normalize observed training values, sort unique tokens lexicographically and assign contiguous zero-based indices separately within each type. Missing values create no entity node or edge. A value unseen in the frozen training vocabulary also creates no edge under this offline proposal; missing and unseen remain distinct states for diagnostics and later fallback study. Phase 4's `__MISSING__` and `__UNSEEN__` category markers do not authorize shared graph nodes or edges. Vocabulary serialization, cutoff provenance, online updates and embedding fallback remain unresolved implementation work.

Transaction inputs use the existing ordered [model feature proposals](../configs/features/model_features.yaml): six scalar features for `hgnn_initial`/`agaep_hgnn_initial`, and those six followed by four proposed additions for both ten-feature expanded vectors. `TransactionID` is alignment metadata; `TransactionDT` is raw relative ordering metadata. `isFraud` is excluded from features, vocabularies, edges and ordinary message passing. Entity nodes are proposed to use learnable, type-specific embeddings $E_t\in\mathbb R^{M_t\times d_t}$; $M_t$ follows the fitted typed vocabulary and $d_t$ is a later Phase 7 choice. No embedding table exists yet.

## Point-in-time availability

For a seed transaction at raw offset $t$, its graph context may include only transaction rows with offset $s<t$. A candidate at $t$ may contribute its own available features and links for scoring, but other rows tied at $t$ cannot supply messages to it; tied rows are one batch evaluated before any update. Every hop of multi-hop message passing must obey the same seed-specific cutoff. A full graph with future transactions masked only at the final classifier would leak through entity representations. Validation replay may use frozen training history and earlier validation rows, never later validation rows. The shared `assert_strictly_prior` guard checks supplied context offsets now; future builders must enforce and test the rule on all graph edges and sampled neighborhoods.

These rules also require training-fitted transforms and feature values available at the scored offset. A single full-training learned embedding can encode later training labels even if edges are filtered for an earlier training seed; Phase 7 must define chronological fitting/evaluation to prevent that parameter-level leakage. Label maturity and production source availability remain open.

High-degree `card3` and `DeviceInfo` hubs can dominate message passing or spread contamination. Existing Phase 3B EDA found one `card3` value linked to 363,155 training transactions. Relation ablation, degree caps and neighbor sampling are candidates for later measured experiments; no removal or sampling threshold is set here. Shared codes are not verified identities or fraud rings. All 15 model risks remain open under the [validation policy](project_validation_policy.md).

## Verification boundary

`fraud_detection.graph.architecture.load_graph_architecture(root)` validates the YAML proposal against the 435-column feature contract, ingestion types, preprocessing policy and frozen Phase 4 model vectors. Synthetic tests check schema counts, reverse relation keys, typed normalization, policy drift, feature order, labels/metadata exclusion and same/future offset rejection. This verifies the contract only; graph tensor integrity, vocabulary fitting, temporal snapshots, hub analysis and hardware portability need their later phase tests.
