# Phase 8B — edge-type attention Generator

The [executed notebook](../notebooks/agaep/02_edge_type_attention_generator.ipynb) exercises `agaep_generator.py` on synthetic and bounded training-only temporal views. This phase implements **continuous attention and keep scores**. It does not sample masks, modify edges, compute an adversarial loss or train either network. The [Phase 8A specification](phase_8a_agaep_architecture.md) remains the mathematical contract; its numerical budget and objective weights remain unset.

## Input and output contract

`build_generator_candidates` accepts a Phase 7C feature-only PyG `Batch` and the **same ordered** Phase 7A `SampledNeighborhood` objects. It validates the full 15-node/28-relation graph, exact reverse edges, local typed indices, disconnected components, six/ten-feature input, each sample's strict-prior offsets and exact alignment of every local forward edge with its batched position. Duplicate links and more than one current association per typed relation are rejected. A candidate is an **existing forward edge from a historical transaction**; local transaction row zero is the current seed and is never a candidate. Its reverse edge has the same position and can later share one perturbation gate.

For $B$ seeds and $R=14$ forward relation types, `GeneratorCandidates` contains seed rows `int64[B]`, a present-type mask `bool[B,R]`, forward-edge positions `int64[C_r]` and component IDs `int64[C_r]` for each relation $r$. Historical rows have raw `TransactionDT` strictly below their own seed's offset; tied and future rows are absent. Global entity embedding IDs remain in the graph's typed `node_index` fields, distinct from local edge positions. Labels are not accepted by the candidate builder or Generator; `validate_hgnn_input` rejects label-bearing graph stores. Missing and unseen associations have no edge to score.

The Generator accepts clean HGNN transaction states $H\in\mathbb R^{N\times64}$ and typed entity states $U_t\in\mathbb R^{M_t\times64}$ obtained from the **same HGNN embedding tables** via `hgnn_entity_states`. Its only fraud context is a learnable null vector $c_0\in\mathbb R^{64}$. The academic report's current-batch fraud-label context is excluded because label-release times are unverified; no label-derived context is implemented in 8B. Inputs must be finite and device-aligned.

## Computation and gradients

Each forward relation has a learned vector $q_r\in\mathbb R^{64}$. A small provisional ELU MLP computes $a_{sr}=f_\phi([h_s,q_r,c_0])$. The softmax runs over **present forward types in that seed component**, producing $\alpha\in[0,1]^{B\times14}$ with row sum one when at least one type is present and zero otherwise. A relation present only through the seed's protected association still participates in attention; it has no perturbation candidate unless a historical edge is also present. Reverse relations inherit their forward type's future gate policy and are not scored independently.

For eligible candidate $e=(i,v,r)$ in seed component $s$, a second provisional ELU MLP receives $[h_s,h_i,U_t[v],q_r,c_0,\alpha_{sr}]\in\mathbb R^{321}$ and outputs one logit $z_e$. The continuous **keep probability** is $p_e=\sigma(z_e/T)$ with neutral default $T=1.0$ in the validated config; this is not a selected hyperparameter. Outputs are `attention[B,14]`, `edge_logits[r][C_r]` and `keep_probabilities[r][C_r]`. No Bernoulli draw or straight-through estimator is used yet. A score-only backward probe verifies gradients to both MLPs, relation embeddings and null context. The future differentiable message path and adversarial-loss gradient remain separate gates.

For hidden width $H$, the two dense MLPs cost roughly $O((BR+C)H^2)$ arithmetic for $C=\sum_r C_r$ candidates, plus $O(E)$ candidate validation over sampled edges. Temporary activations are $O(BRH+CH)$ and outputs $O(BR+C)$; existing HGNN states and graph storage are additional. Each seed uses its own component even when typed global entity IDs coincide. High-degree hubs still increase sampled $C$ according to Phase 7A fanouts; no topology is pruned or reweighted here.

## Experiment plan and boundary

| Identifier | Planned experiment | Status |
|---|---|---|
| E1 | Supervised pretraining of the shared HGNN discriminator; preserve the baseline checkpoint and provenance before adversarial updates. | Retained, pending full run. |
| E3 | AGAEP-HGNN from the preserved E1 checkpoint using BCE-based clean and perturbed seed objectives on matched chronological periods. | Retained, pending later implementation and approval. |
| E4 | AGAEP-HGNN with Focal Loss under a controlled comparison against E3. | Optional, pending justification and budget. |

E2 and E5 are removed as **standalone training experiments**. Their identifiers reserve no compute run or model candidate; any useful mechanism must be evaluated as a prespecified ablation within the retained comparisons. No loss, threshold, fanout, perturbation budget or training setting is selected here.

Focused tests cover dimensions, per-component softmax, absent/isolated relations, finite values, gradients, deterministic evaluation, future-feature invariance, current-edge rejection, timestamp violations, label-bearing graphs and mismatched or cross-component edge positions. They establish scoring and structural controls only. [Phase 8C](phase_8c_differentiable_perturbation.md) implements paired budgeted gates and the weighted HGNN path; [Phase 8D](phase_8d_adversarial_training.md) verifies bounded alternating updates. Full-data adversarial training, validation outcomes and serving availability remain open. All 15 model risks remain open.

In the executed notebook's **one** training-only Apple Silicon CPU view (fanout 5, two hops, seed at the midpoint of chronological training), the local graph had 46 transactions, 121 typed entity rows, 446 historical forward candidates and 14 present relation types. The final run took 0.668 s including verified portable loading and reached 855.2 MiB whole-process peak RSS. These volatile values are diagnostic, include imports and model construction, and do not estimate full-data throughput or fraud performance.
