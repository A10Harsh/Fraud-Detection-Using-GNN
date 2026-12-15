# Research specification and validation: AGAEP-HGNN

**Reproduction status: insufficient for faithful reproduction.** The report supports the design outline but leaves the generator’s gradient path, objectives, graph schema, and experiment configuration unresolved.

Source: `gnn project.docx`, *Unmasking Fraud Rings Using HGNN*, supplied by the project owner; SHA-256 `b5dca122ee0c73b906ec127832c906dec1bc5333dd8389e36133e3a7018c2b3d`. Review covers text, both result tables, and all 14 embedded figures. Locators use report sections/figures; page numbers are not asserted. **R** = report-derived claim, not independently reproduced; **I** = technical interpretation or reference mathematics; **U** = unresolved; **P** = proposed validation/enhancement, not the original method. Consult relevant sections plus §9. Do not turn I/P into research facts or fill U with library defaults.

## 1. Dataset and preprocessing

**R — Report §§3.1, 3.3–3.3.1, 4.1; Fig. 3.** IEEE-CIS: `train_transaction.csv` has **590,540** rows; `train_identity.csv` approximately **144k**. Fig. 3 shows labels `(590540,)`, **20,663** fraud cases (approximately **3.5%**). Named fields: `TransactionID`, `TransactionDT`, `TransactionAmt`, `ProductCD`, `card1`–`card6`, address/email fields, V features; identity includes `DeviceType`, `DeviceInfo`, `id_01`–`id_38`. Polars handles CSV preprocessing; NumPy handles tensor/normalization operations.

**R/U.** §3.3 states **401 features**, including “393 anonymized Vesta features”; §3.2.1 says **400 features**. Whether counts include the target is unstated. §3.3 calls `card6` a **10k+** cardinality field; no cardinality table supports this. §3.3.1 calls `TransactionDT` a Unix timestamp and specifies **train `DT < 180000`; test `DT >= 180000`**. Preserve this threshold; units, origin, timezone, split counts, and validation interval are absent. These are unverified dataset descriptions, not validated schema facts.

**U.** Identity join key/type/cardinality; missing values and imputation; duplicate IDs; categorical vocabulary fitting; scaling formula/fit scope; target field name; label availability; mapping from source columns to `device`, `devtype`, `os`, `browser`; data versions. No resampling or synthetic oversampling procedure is reported.

## 2. Features and graph schema

**R — Report §§3.2.1, 3.3.2, 4.2.2; Figs. 1–3.** One node per transaction; features **(590540, 6)**. Features include log-scaled amount, cyclical time encodings (hour-of-day sine/cosine given as examples), and a small set of categorical indicators. Entity IDs use trainable `nn.Embedding`, without dense handcrafted features. **U:** exact six slots, log vs `log1p`, normalization, cyclic periods/origin, categorical indicators and encodings.

**R.** Fig. 3 prints these forward relations and edge counts; all tuples are `('txn', 'has_<type>', '<type>')`:

| Entity type | Edges | Entity type | Edges |
| --- | ---: | --- | ---: |
| card1 | 583716 | card2 | 581607 |
| card3 | 588943 | card4 | 588963 |
| card5 | 586242 | card6 | 588969 |
| addr1 | 524635 | addr2 | 524798 |
| p_email | 496084 | r_email | 137291 |
| device | 117832 | devtype | 140816 |
| os | 77564 | browser | 140259 |

**R/U.** Fig. 3 explicitly says **14 entity types**; Fig. 2 lists the same types. This enumerates **15 total node types** including `txn`. Conversely, Fig. 1 and §3.2.1 claim **14 total**, with §3.2.1 describing **13 entities**, “4 email domains,” and “device/IP.” No IP relation appears in Fig. 3. The report repeatedly claims **29 directed edge types**. Reverse tuples such as `('devtype','rev_has_devtype','txn')` appear in §5.1.2, but a complete reverse inventory is absent. Fourteen forward plus fourteen reverse relations would give **28**, leaving the 29th unexplained. Do not add a self-loop or transaction→transaction relation to reconcile it.

**I/U.** Counts below the transaction count are compatible with omitted missing associations but do not establish that policy. Entity cardinalities, null handling, index mapping, duplicate/coalescing rules, edge attributes and reverse synchronization are absent. Fig. 2’s red/green transactions are visualization labels, not separate node types or documented input features. Curved links between transaction triangles in Figs. 7–12 could be visualization overlays; no typed construction rule is given.

## 3. HGNN discriminator and tensor contract

**R — Report §§3.2.1, 4.2.1–4.2.4.** Transaction linear projection **6→64**; entity embeddings; **two** `HeteroConv` layers, each with the stated **29** relation-specific `SAGEConv` channels. SAGE uses **mean neighbor aggregation**. Residuals, `LayerNorm`, dropout **0.2**, and nonlinear activation are described. The final transaction head is linear **64→1**, producing fraud logits. Input uses `x_dict`, `edge_index_dict` / PyG `HeteroData`.

**I — shape consequences, not additional reported parameters.** Let `N_t` be sampled nodes of type `t`, `M_t` its global vocabulary size, `E_r` edges of relation `r`:

| Tensor | Shape / constraint |
| --- | --- |
| Transaction input / projected representation | `N_txn × 6` / `N_txn × 64`; projection weight `64 × 6` |
| Entity embedding table / lookup | `M_t × d_t` / `N_t × d_t`; `d_t=64` is plausible, **not explicitly specified** |
| Relation connectivity | integer `edge_index[r]`: `2 × E_r`, source row then destination row |
| Relation output into type `t` | `N_t × 64`; combined width must fit residuals and subsequent layers |
| Final transaction logits | one per transaction; head weight `1 × 64`; squeezed shape unspecified |

**I — library reference, not the complete research forward equation.** For relation `r:s→t`, the ordinary mean GraphSAGE form is

\[
m_{v,r}=W_{r,\mathrm{root}}h_v+
W_{r,\mathrm{nbr}}\frac{1}{|\mathcal N_r(v)|}\sum_{u\in\mathcal N_r(v)}h_u.
\]

For source/target widths `d_s,d_t`, the weights have shapes `64 × d_t` and `64 × d_s`; both become `64 × 64` when widths align. Biases omitted; root/projection/normalization flags are unreported. This is the [PyG 2.7 SAGEConv reference](https://pytorch-geometric.readthedocs.io/en/2.7.0/generated/torch_geometric.nn.conv.SAGEConv.html), not evidence of exact research flags. Relation outputs require a separate combination operator: [HeteroConv](https://pytorch-geometric.readthedocs.io/en/2.7.0/generated/torch_geometric.nn.conv.HeteroConv.html) supports several and defaults to `sum`; the report does not select one. Do not equate within-relation mean with across-relation mean.

**U.** Activation, exact residual/normalization/dropout ordering, per-type normalization parameters, layer weight sharing, biases, embedding initialization, isolated-node handling. §3.2.1 claims both transaction fraud and real/fake **graph** predictions; §4.2.4 specifies only the fraud head. Graph pooling, real/fake head and target granularity are missing.

**R/I — figure correction.** Fig. 4 actually shows an autograd fragment for `user__follows__user`, weights `(16,8)`, bias `(16,)`, output `(5,16)`. It does not show the claimed two-layer, 64-wide fraud model, LayerNorm/dropout or fraud head; its caption overstates its contents.

**I.** Forward `txn→entity` aggregates transactions at entities; reverse `entity→txn` sends entity representations back. Two layers can carry `txn→entity→txn` information. §5.1.2’s description of reverse edges alone “aggregating messages from all transactions” omits the preceding forward step. GraphSAGE’s root term and an explicit residual are distinct operations.

## 4. AGAEP generator, attention and gradient path

**R — Report §§3.2.1, 3.6, 4.3.1–4.3.3; Fig. 5.** AGAEP means **Attention-Guided Adaptive Edge Perturbation**. G averages embeddings of fraudulent transactions in the current batch, applies a PyTorch `Sequential` EdgeTypeAttention network with softmax over the stated **29** relation types, modulates individual edge logits, and samples Bernoulli masks for add/remove perturbations. It claims a Straight-Through (ST) estimator enables training. Fig. 5 is a conceptual branch diagram listing mean embedding, attention/softmax, logits/Bernoulli, classification/discrimination and evaluation; it supplies no tensor dataflow, layer dimensions or equations.

**I — notation for the prose, not recovered implementation:** with fraud-context set `F`, embedding dimension `d`, and relation scores `a`,

\[
c=|F|^{-1}\sum_{i\in F}h_i\in\mathbb R^d,\qquad
a=f_\theta(c)\in\mathbb R^{29},\qquad
\alpha_r=\frac{e^{a_r}}{\sum_q e^{a_q}}.
\]

The softmax equation describes the named normalization; temperature or score rescaling is unknown. Per-candidate edge logits/probabilities/masks would each have length `K_r`; `K_r` is unspecified and need not equal existing `E_r` if additions are allowed. `m_e ~ Bernoulli(p_e)` expresses the stated sampling, but `p_e`’s formula is absent. Do **not** assume concatenated endpoint embeddings, `p=σ(α·logit)`, or that mask `1` means deletion.

**U.** Whether `F` uses true labels or predictions; source/age of embeddings; detached vs shared D embeddings; behavior when `F` is empty; attention input widths, hidden layers and activations; edge-score network; stable relation ordering; absent relations in a batch; independent vs coupled forward/reverse masks. No candidate non-edge distribution, perturbation budget/rate, fraud-only scope, degree constraints, or preservation of valid categorical associations is given. Masking existing edges alone cannot implement additions.

**I — critical gradient limitation.** ST supplies a surrogate derivative; a discrete graph is not thereby mathematically differentiable. A conventional illustrative form is

\[
\widetilde m=\operatorname{stopgrad}(m-p)+p,
\quad \widetilde m_{\rm forward}=m,\quad
\partial\widetilde m/\partial p=1.
\]

This is **not** the report’s specified estimator. The [PyTorch ST reference](https://docs.pytorch.org/docs/2.9/generated/torch.nn.functional.gumbel_softmax.html) illustrates this hard/soft gradient construction; it does not establish use of Gumbel-Softmax here. If masks are converted to Boolean indices and used only to select integer `edge_index` columns, the discriminator loss has no ordinary differentiable path back through that selection. Standard SAGEConv has no `edge_weight` argument, so simply passing a mask through HeteroConv is insufficient. How masks enter floating-point messages, and whether degree normalization changes, are **U**. No gradient trace or code validates G learning from D; this is a reproduction blocker, not proof that the original code failed.

## 5. Losses and adversarial training

**R — Report §§3.4–3.4.1, 3.6, 4.3.4–4.3.5, 5.1.** Pretrain D with Focal Loss → train G/D adversarially on original and perturbed graphs → supervised fine-tune with “robust weights” and Focal Loss → temporal evaluation. Binary cross-entropy, attention-guided weights, joint supervised/robustness loss and min–max optimization are named. The report contains **no explicit mathematical loss/attention/ST equations** in text or figures (also no native Word math/OLE objects).

**I — standard loss reference only.** For binary target `y∈{0,1}`, logit `z`, `p=σ(z)`, `p_t=yp+(1−y)(1−p)`, `α_t=αy+(1−α)(1−y)`, `γ≥0`, the conventional forms are

\[
\ell_{\rm BCE}=-\log p_t,\qquad
\ell_{\rm focal}=-(1-p_t)^\gamma\log p_t,
\qquad \ell_{\rm balanced\ focal}=-\alpha_t(1-p_t)^\gamma\log p_t.
\]

These distinguish common variants ([Lin et al., §3, Eqs. 1–5](https://arxiv.org/html/1708.02002v2#S3)); the report does not identify its variant, `γ`, `α_t`, reduction or class/sample weights. No composite `L_D`/`L_G` can be reconstructed without inventing targets, terms, signs and coefficients. Fooling a real/fake head is not automatically equivalent to maximizing fraud misclassification; the reported G objective does not resolve this.

**U.** Pretraining/adversarial/fine-tuning epochs; optimizer/LR/scheduler; D:G update ratio; perturbation penalties; checkpoint selection; meaning of “robust weights”; freezing/detachment schedule.

**I.** For an alternating interpretation, G’s step must retain differentiation through D to perturbations even if D parameters are frozen; a blanket `no_grad()` would break that path. Whether that protocol was used is unreported. Focal Loss addresses easy-example dominance but does not demonstrate calibration or adequate minority recall.

## 6. Sampling and environment

**R — Report §§3.1, 3.6, 4.1.** PyG `NeighborLoader` mini-batch subgraphs; Python **3.11+**, PyTorch **2.6.0+**, PyG **2.7.0+**, NVIDIA GPU/CUDA **12.4+**, Linux cloud notebook such as Kaggle/Colab. Polars and scikit-learn “latest”; NumPy unversioned. No GPU model, memory, lockfile or measured resource usage. Only model numeric settings given are those in §§2–3; no training batch size or learning rate is supplied.

**U.** Per-relation/per-hop fanouts, sampling depth, seed nodes, replacement, shuffle, subgraph type, temporal constraints, positive sampling, train/eval sampler differences, seeds, and full-graph vs sampled inference. Two HGNN layers do not establish the actual sampling fanouts/depth.

**I.** [NeighborLoader](https://pytorch-geometric.readthedocs.io/en/2.7.0/modules/loader.html#torch_geometric.loader.NeighborLoader) relabels sampled nodes locally; `n_id` maps to global IDs and the initial `batch_size` nodes are seeds. Stable entity embedding lookup must respect that mapping. Seed supervision and neighbor context require explicit masks: supervising every sampled transaction could include holdout labels or count nodes repeatedly. The report provides no such logic.

## 7. Evaluation, metrics and attention results

**R — Report §§3.4–3.5, 4.3.5, 5.1.1.** Final temporally held-out HGNN after AGAEP training/fine-tuning:

| Metric | Report value | Validation interpretation (I/U) |
| --- | ---: | --- |
| ROC AUC | 0.7526 | No baseline/uncertainty establishes superiority |
| Average Precision | 0.1765 | Does not establish high precision at high recall; no PR curve supplied |
| F1 | 0.0982 | `2PR/(P+R)≈0.09826` from rounded P/R; compatible with rounding uncertainty |
| Recall | 0.0549 | 5.49%; table prose instead says **11.84%** |
| Precision | 0.4675 | 46.75%; table prose instead says **37.32%** |
| Accuracy | “.9653%” | Narrative (§§5.1.1, 6.1); fraction vs percent unresolved |

**U.** Test sample/positive counts, threshold, score aggregation, clean vs attacked identity of the reported table, threat model/attack budget/access, repeated runs, confidence intervals, split/threshold selection and raw predictions. §3.2 claims **7–12% higher adversarial AUC** than vanilla HGNN without supporting scores or clarifying relative percent vs percentage points. No XGBoost results or reproducible baseline settings are supplied. AP is named; do not silently replace it with trapezoidal PR-AUC.

**I.** At the full-data prevalence, an all-negative classifier has accuracy `1−20663/590540≈96.501%`; this contextualizes, but cannot validate, an intended 96.53% accuracy because test prevalence is unknown. Reported recall implies approximately 94.51% of positives missed at its unknown operating point, inconsistent with unqualified claims of strong detection.

**R — §5.1.2.** Top attention entries:

| Exact relation | Weight |
| --- | ---: |
| `('devtype','rev_has_devtype','txn')` | 0.0354 |
| `('p_email','rev_has_p_email','txn')` | 0.0354 |
| `('txn','has_card2','card2')` | 0.0352 |
| `('txn','has_devtype','devtype')` | 0.0351 |
| `('device','rev_has_device','txn')` | 0.0351 |

**I/U.** Uniform 29-way attention is `1/29≈0.03448`; the maximum is approximately **2.66% above uniform**. The full vector, batch averaging and variance are missing. Attack attention is not causal importance or demonstrated vulnerability; probability modulation, edge counts and actual perturbations also matter. The small ranking differences do not establish the report’s “highest predictive power” claims.

## 8. Leakage, unseen entities and visual evidence

- **I/U — Report §§3.3–3.4.** A temporal label split alone does not prevent future transactions influencing training through `txn→entity→txn`. Graph snapshots, vocabulary/normalization fit dates, label maturity and per-query neighbor cutoffs are unspecified. Reusing known entities across time is not intrinsically leakage; accessing their future edges/features/labels is. The training/evaluation graph regime is unresolved.
- **I/U — §§4.2.2, 4.3.1.** Learned per-ID entity embeddings require stable vocabulary and handling of unseen/untrained entities. GraphSAGE’s inductive aggregation does not itself define an OOV lookup policy. No unseen-entity evaluation, fallback or update policy exists in the report. True holdout labels used for G fraud context would require a declared oracle attack evaluation, not ordinary label-free inference.
- **R/I — §§3.2.1, 3.3.1, 5.1.3; Figs. 6–10.** Claims that card-sharing signals risk **5×** more than IP-sharing or that sharing `card4` across **50+** transactions signals rings lack supporting calculations. Shared categorical values need not identify a person/card or criminal group. The visuals show labeled mixed neighborhoods, not independently validated rings, camouflage attacks or embedding quality; Fig. 6 also contains a dense shared neighborhood despite its “largely isolated” narrative.
- **R/I — §5.1.4; Figs. 11–14.** Explorer screenshots are UI evidence. Fig. 12 selects **All Cases**, contrary to the text’s “Fraud Cases Only.” Fig. 13 labels `p_email:aol.com` high risk and calls it an email address; it is a displayed domain value, not evidence of a single actor. Ground-truth vs predicted colors/risk scores and highlighted-edge construction are unresolved. Loading percentages provide no latency benchmark.
- **R/U.** No calibration, cost/capacity analysis, subgroup evaluation, prospective drift study or statistical robustness validation. Report §6.2 lists H-GAT, streaming graph updates and API/mobile integration as **future work**, not implemented research architecture.

## 9. Reproduction gate and proposed validation

**U — required source evidence:** original graph-builder/model/training code or author decisions covering (1) exact six features, join/vocab/time rules and complete typed schema; (2) entity dimensions, layer order and both D heads; (3) G/attention networks, candidate edges, mask semantics and differentiable message path; (4) exact losses, optimizer/update/sampling schedule and seeds; (5) split manifests, checkpoints, clean/attacked predictions and metric logs. Until resolved, an implementation would be a documented adaptation, not a faithful reproduction.

**P — future validation, not claimed research behavior:** trace finite nonzero G/attention gradients from D’s attack objective (separately from direct regularizers); validate relation/reverse consistency and edge budgets; test global/local embedding IDs, empty-fraud batches and unseen entities; audit temporal boundaries and label access; compare identical-split clean/attacked HGNN and AGAEP-HGNN with fixed evaluation rules. Any chosen OOV handling, weighted-message mechanism, revised split or loss formula requires an explicit design decision; this review selects none.

Track unresolved choices by development phase in the [research decision register](research_decisions.md). Any implementation decision unsupported by the original report requires recorded experimental justification and explicit project-owner/user approval before adoption. Finalizing this specification approves no such choice; all current register items remain open.
