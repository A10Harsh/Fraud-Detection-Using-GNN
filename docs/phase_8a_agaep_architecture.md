# Phase 8A — AGAEP-HGNN architecture proposal

**Status:** specified and synthetically demonstrated; [Phase 8B](phase_8b_agaep_generator.md) implements continuous Generator scores, [Phase 8C](phase_8c_differentiable_perturbation.md) adds budgeted paired gates and weighted HGNN aggregation, and [Phase 8D](phase_8d_adversarial_training.md) verifies bounded alternating updates. Full-data adversarial training remains pending. See the [executed notebook](../notebooks/agaep/01_architecture_and_mathematics.ipynb), [configuration](../configs/models/agaep_hgnn.yaml), [HGNN architecture](phase_7b_hgnn_architecture.md) and [validation policy](project_validation_policy.md).

## Source boundary

The uploaded academic report, `gnn project.docx` (SHA-256 `b5dca122ee0c73b906ec127832c906dec1bc5333dd8389e36133e3a7018c2b3d`), is the source for the **report claims** below; see sections 3.2–3.4 and 4.2–4.3. Its descriptive claims are not verification of code, experiments or metrics in this repository. The current 15-node/28-directed-relation graph and Phase 7 HGNN are implemented project contracts. The Phase 8A mechanism below is a proposal, not an exact report reproduction.

| Origin | Established here |
|---|---|
| Uploaded report, §§3.2, 4.2 | Two-layer `HeteroConv` with relation-specific mean `SAGEConv`, 64-wide transaction projection, learnable entity embeddings, residuals, LayerNorm and dropout 0.2. It describes six transaction features including log amount and cyclical time encodings. It claims 29 directed types but inconsistently says both 14 total node types and `txn` plus 14 entity types. |
| Uploaded report, §§3.4, 4.3 | Generator uses mean embeddings of fraudulent nodes in the **current batch**, softmax `EdgeTypeAttention`, edge logits, Bernoulli masks and a straight-through estimator. It describes adding/removing edges, supervised pretraining with Focal Loss, and joint adversarial training, without a precise budget or complete objective. Section 3.2.1 claims a real/fake graph head; §4.2.4 instead describes only a transaction fraud logit. |
| Implemented Phase 6–7 | 14 entity types plus `txn`, 14 forward and 14 reverse relations; six/ten transaction features; seed-local strict-prior sampling; disconnected mini-batches; HGNN with 64-wide projection and typed embeddings, two `HeteroConv`/`SAGEConv` layers, residual LayerNorm–ELU–dropout and seed logits. |
| Phase 8A proposal | Reuse one shared HGNN discriminator; normalize attention over present forward types and tie reverse gates; perturb **existing historical edges only**; require released prior labels or a null context; use seed-only BCE objectives and staged training. These departures protect temporal eligibility and comparison integrity. Numerical budget and objective weights remain unset. |

The report's 29th relation is not identified by a complete relation schema: 14 observable entity associations yield 14 forward and 14 reverse types. Its feature examples do not define the repository's [six/ten-feature ordered contracts](phase_6a_graph_architecture.md). The report also states performance gains and test metrics, but no matching artifacts or provenance were supplied for this phase; they are not accepted as current project results. The real/fake head, new-edge generation, batch-label context and Focal Loss pretraining are **report descriptions**, not Phase 8A decisions. Any later adoption requires a specified objective, causal eligibility and controlled evidence.

## Architecture and tensor contract

```mermaid
flowchart LR
  I[Train-only features and frozen typed vocabularies] --> S[Phase 7A strict-prior sampler]
  S --> B[Phase 7C disjoint seed views]
  B --> D[Shared HGNN discriminator]
  D --> C[Clean seed logits]
  B --> G[Proposed generator: context, attention, edge scores]
  G --> M[Paired historical edge gates]
  B --> M
  M --> W[Required differentiable weighted message adapter]
  W --> D
  D --> P[Perturbed seed logits]
  C --> L[Seed-only supervised objective]
  P --> L
```

Let a mini-batch have $B$ **disconnected** seed components, $N$ local transaction nodes, $M_t$ local nodes for entity type $t$, and $E_r$ directed edges of relation $r$. The transaction matrix is $X\in\mathbb R^{N\times d_x}$ for $d_x\in\{6,10\}$; each typed global embedding table is $U_t\in\mathbb R^{|V_t|\times64}$. Local entity indices address $U_t$ but never merge seed components. Forward/reverse edge tensors are `int64[2,E_r]`; each reverse tensor is the row flip of its forward tensor. Both clean and perturbed discriminator calls return $B$ raw logits, and the reusable HGNN exposes $N\times64$ transaction states. `TransactionID` aligns rows, raw `TransactionDT` sets cutoff, and `isFraud` supplies seed-only training loss; none enters $X$, topology or ordinary message passing.

### Context and edge-type attention — proposal

For seed $s$ at offset $\tau_s$, define $F_s=\{i: i\text{ is a training fraud},\ \tau_i<\tau_s,\ \text{label-release}_i\le\tau_s\}$. A candidate context is $c_s=|F_s|^{-1}\sum_{i\in F_s}\operatorname{stopgrad}(h_i)$ when $F_s$ is nonempty, otherwise a learned null vector $c_0\in\mathbb R^{64}$. This is **not currently deployable as a label-derived input**: IEEE-CIS provides no verified label-release timestamps. Until availability is evidenced, use the null context for validation and serving, and do not use validation labels. Training-only fraud context is a proposed experiment requiring a parity and leakage review.

For each forward relation $r$ present in seed component $s$, let $a_{sr}=f_\phi(c_s,h_s,q_r)\in\mathbb R$, with learnable relation representation $q_r\in\mathbb R^{64}$. Normalize only over **present forward types** $R_s$: $\alpha_{sr}=\exp(a_{sr})/\sum_{u\in R_s}\exp(a_{su})$. An absent relation has no attention mass; $R_s=\varnothing$ yields no candidate edges and the clean graph. The reverse of type $r$ shares its forward attention value. Attention is a learned perturbation policy, not causal feature importance.

For an eligible historical forward edge $e=(i,v,r)$, candidate score $z_e=g_\phi(h_s,h_i,U_t[v],q_r,c_s,\alpha_{sr})$ gives $p_e=\sigma(z_e/T)$ and sampled keep mask $m_e\sim\operatorname{Bernoulli}(p_e)$. The straight-through surrogate $\widetilde m_e=\operatorname{stopgrad}(m_e-p_e)+p_e$ has discrete forward value and surrogate gradient $\partial\widetilde m_e/\partial p_e=1$. A **single** $m_e$ gates both directed copies. Seed-to-observed-entity edges always have gate one; no missing/unseen association, new edge, self-loop, hub cutoff or cross-seed edge is introduced. A proposed cap $\sum_{e\in C_s}(1-m_e)\le\lfloor\rho |C_s|\rfloor$ protects a configurable per-seed perturbation budget; $\rho$ is unset. The future implementation must specify a differentiable cap or projection and verify it does not silently bias the objective.

### Differentiable message path — unresolved implementation choice

The current discriminator uses PyG `SAGEConv` over integer `edge_index` and does not accept edge weights. Slicing `edge_index` with $m_e$ destroys the generator gradient. A later compatible adapter must preserve the HGNN root transform, typed relation operators, active-relation reduction and residual blocks while replacing the neighbor mean with $\bar h_{v,r}=\frac{\sum_{e=(u,v,r)}\widetilde m_e h_u}{\max(\epsilon,\sum_{e=(u,v,r)}\widetilde m_e)}$. For zero retained neighbors, define the neighbor contribution as zero and preserve the root path. The adapter's clean all-one output must match the existing HGNN within numerical tolerance before any adversarial run. Detached discriminator **parameters** still permit gradients through its operations to $\phi$; wrapping its forward pass in `no_grad` would sever that path. Exact adapter design and matching tolerance remain open.

## Objectives and training sequence

For seed labels $y_s$ and logits $\ell_s$, $L_{sup}(\ell,y)=B^{-1}\sum_s\operatorname{BCEWithLogits}(\ell_s,y_s)$. Let $\ell^0=D_\theta(G^0_s)$ be clean and $\ell^m=D_\theta(G^m_s)$ perturbed logits, with seed-only labels. A proposed discriminator objective is $L_D=L_{sup}(\ell^0,y)+\lambda_{adv}L_{sup}(\ell^m,y)$. A proposed adversarial generator objective is $L_G=-L_{sup}(\ell^m,y)+\lambda_{budget}P(m,p,\rho)$, where $P$ penalizes expected and/or actual budget violation. All $\lambda$ values and $\rho$ remain unset; BCE is a baseline contract, and any Focal Loss comparison requires a controlled later experiment. There is no real/fake discriminator head.

1. **Supervised pretraining:** Train the existing HGNN on clean strict-prior seed views with the Phase 7D loop. Preserve an immutable checkpoint and provenance as the HGNN baseline before any adversarial update. Do not use the Generator.
2. **Generator step:** Restore or continue from that shared discriminator state; freeze $\theta$, enable $\phi$, sample only eligible paired gates, compute $L_G$ through the differentiable weighted path, then update $\phi$. Check nonzero finite gradients from the **adversarial loss alone**, not merely from the budget penalty.
3. **Discriminator step:** Freeze $\phi$ and detach gates; update $\theta$ using clean and perturbed seed losses. Do not feed labels to graph features or select neighbors by labels.
4. **Validation:** Use frozen train-fitted features/vocabularies, chronological replay and natural prevalence. Compute clean and prespecified perturbation diagnostics without validation-label-derived context. Keep the baseline checkpoint separate from the adversarial candidate. Phase 9 will compare matched periods and seeds; no model is selected here.

## Cost and failure modes

For $K=2$ layers, $R=28$ directed relations, hidden width $H=64$, $E=\sum_r E_r$, and local nodes $V=N+\sum_t M_t$, a weighted sparse pass is approximately $O(K(EH+RVH+VH^2))$ time and $O(VH+E)$ activation/edge memory, before optimizer states. The provisional Phase 8B dense attention and edge MLPs add $O((14B+E_c)H^2)$ arithmetic and $O(14BH+E_cH)$ temporary activations for $E_c$ historical forward candidates. Unrestricted hub neighborhoods increase $E_c$ and edge-gate memory; existing bounded sampling limits growth without deleting topology. Alternating updates require extra discriminator passes and optimizer state. Actual resources depend on batch, fanout, precision and hardware; the bounded Phase 8B measurement is not full-training throughput.

Failure modes requiring later tests include zero/near-zero gate denominators, high-variance straight-through estimates, saturated probabilities, collapsed all-keep/all-drop policies, attention overfitting to rare relations, fraud-context label delay, validation/serving context mismatch, reverse-mask asymmetry, active-relation mismatch, nondeterministic Bernoulli draws, oversized hubs, non-finite gradients and generator gradients flowing only through a regularizer. Model-level temporal and cross-seed invariance must be repeated with the weighted adapter. All 15 model risks remain open.

## Phase boundary

The YAML deliberately leaves budget, adversarial weights and update ratio `null`. Its validator checks the graph/HGNN contract and rejects changes to temporal, reverse and label-sensitive policy fields. The neutral score temperature and continuous scoring MLP are implemented in [Phase 8B](phase_8b_agaep_generator.md); [Phase 8C](phase_8c_differentiable_perturbation.md) adds mask sampling, budget projection, weighted aggregation and a synthetic discriminator-to-Generator gradient check. The alternating training loop, tuning and full-data performance remain later work.
