# Research specification: AGAEP-HGNN

Source: `gnn project.docx`, *Unmasking Fraud Rings Using HGNN* (original report supplied by project owner). Section and figure locators below refer to that report. This is a transcription-oriented implementation reference, **not** a corrected or complete algorithm. Preserve reported values; resolve items in §9 before coding.

## 1. Dataset, split, preprocessing — §§3.3–3.3.1, 4.1; Fig. 3

- IEEE-CIS Fraud Detection: `train_transaction.csv` **590,540** transactions; `train_identity.csv` **144k** rows. Join key and join type are **unspecified**. Report describes **401 features** (including **393 anonymized Vesta features**, timestamps/IDs), elsewhere “590k transactions × 400 features.” Fraud prevalence is approximately **3.5%**; Fig. 3 shows **20,663** fraud labels among **590,540** transactions.
- Transaction fields named: `TransactionID`, `TransactionDT`, `TransactionAmt`, `ProductCD`, `card1`–`card6`, `addr1`–`addr2`, email domains, V features. Identity fields named: `DeviceType`, `DeviceInfo`, `id_01`–`id_38`. `TransactionDT` is called a Unix timestamp in §3.3.1; its epoch and timezone are **unspecified**.
- Stated chronological split: **train `TransactionDT < 180000`; test `TransactionDT >= 180000`** (§3.3.1). Validation interval, label maturity, graph boundary handling, and whether the threshold is relative time are **unspecified**. Polars is used for CSV processing; NumPy for tensor/normalization operations (§§3.1, 3.6). No imputation, scaling fit scope, categorical encoding, or missing-value policy is specified.

## 2. Features and heterogeneous graph — §§3.2.1, 3.3.2, 4.2.2; Figs. 2–3

- One transaction node per row. Transaction node feature matrix is **(590540, 6)** in Fig. 3. Six-dimensional features include log-scaled `TransactionAmt`, cyclical time encoding (e.g. hour-of-day sine/cosine), and “a small set of categorical indicators.” The exact six slots, formulas, time origin, categorical mapping, and normalization parameters are **unspecified**.
- Entity nodes use trainable `nn.Embedding` indexed by unique entity values, with no dense handcrafted features. The report names `card1`–`card6`, `addr1`, `addr2`, `p_email`, `r_email`, `device`, `devtype`, `os`, `browser`: **14 entity types plus `txn` = 15 node types** by enumeration. §§3.2.1 and 3.3.2 alternatively state **14 total node types** and “transactions + 13 entities.”
- Typed transaction→entity relations are `has_<type>`; reverse entity→transaction relations are `rev_has_<type>` (e.g. `('txn','has_card1','card1')`, `('devtype','rev_has_devtype','txn')`). The 14 named forward relations imply 28 with reverses, while the report repeatedly specifies **29 directed edge types**. The 29th type, null entity policy, duplicate-edge policy, and reverse-edge construction are **unspecified**.
- Fig. 3 forward edge counts, in type order `card1`–`card6`, `addr1`–`addr2`, `p_email`, `r_email`, `device`, `devtype`, `os`, `browser`: **583716, 581607, 588943, 588963, 586242, 588969, 524635, 524798, 496084, 137291, 117832, 140816, 77564, 140259**. Figure 2 depicts transaction labels as node colors for visualization; label use in graph construction is **not** specified.

## 3. HGNN discriminator D — §§3.2.1, 4.2.1–4.2.4; Fig. 4

- Input: PyG `HeteroData` / `x_dict`, `edge_index_dict`. Project transaction **6→64** with a linear layer; entity IDs map to learned embeddings (embedding dimension implied to match hidden size **64**, but not explicitly stated).
- **Two** `HeteroConv` layers, each with one relation-specific `SAGEConv` for each of the stated **29** edge types. `SAGEConv` uses **mean** neighbor aggregation. Each layer uses nonlinear activation, residual connection, `LayerNorm`, and dropout **0.2**; activation function, operation order, HeteroConv relation aggregation operator, and behavior for node types with no incoming messages are **unspecified**.
- Fraud head: linear **64→1** on transaction embeddings, producing one fraud logit per transaction. §3.2.1 also claims a real/fake graph output; §4.2.4 specifies only the fraud head. Graph-level pooling and real/fake head are **unspecified**. Fig. 4 is an autograd diagram labeled `user__follows__user` with `(16, 8)` weights and `(5, 16)` output, so it does **not** document the stated fraud model’s layer dimensions.

## 4. AGAEP generator G and EdgeTypeAttention — §§3.2.1, 4.3.1–4.3.3; Fig. 5

- Generator derives a fraud context by averaging embeddings of fraudulent transaction nodes in the current batch. Which embedding layer, whether labels are available to G at evaluation, and empty-fraud-batch behavior are **unspecified**.
- `EdgeTypeAttention` is described as a PyTorch `Sequential` network scoring **29** edge types from current-batch fraud context; softmax normalizes the scores. Its inputs, layer widths, activation, temperature, and mapping to edge scores are **unspecified**.
- G scores individual edges, modulates scores by edge-type attention, samples Bernoulli masks, and applies a Straight-Through (ST) estimator so discrete perturbations can receive gradients. The report says **add/remove** edges and “up to 29 edge types.” Candidate non-edges, mask semantics, edge budget/rate, validity constraints, and exact ST gradient are **unspecified**. No precise generator architecture or pseudocode is given.

## 5. Equations, objectives, training — §§3.2, 3.4–3.4.1, 3.6, 4.3; Fig. 5

- The report provides **no numbered equations or exact mathematical formulas** for attention, perturbation, Focal Loss, the discriminator’s joint supervised/real-fake objective, generator objective, or min–max optimization. It names Focal Loss, binary cross-entropy, attention-guided perturbation weights, and a joint loss; **γ, α/class weights, loss coefficients, reduction, and signs are unspecified**. Do not treat a standard textbook formula as the report’s exact research formula.
- Stages described: (1) pretrain D for fraud classification using Focal Loss; (2) introduce G perturbations and update D on original and perturbed graphs under a joint classification/robustness objective; (3) supervised fine-tuning using robust weights; (4) evaluate on a temporal holdout. G is progressively optimized to deceive D; update ratio, freeze schedule, optimizer, learning rate, epochs, early stopping, checkpoint rule, and random seed are **unspecified**.
- PyG `NeighborLoader` supplies mini-batch subgraphs (§§3.6, 4.1). Fanouts, number of layers sampled, seed node set, batch size, shuffling, and temporal sampling constraints are **unspecified**.

## 6. Environment and stated hyperparameters — §§3.1, 3.6, 4.1–4.2

| Item | Reported value |
| --- | --- |
| Python | 3.11+ |
| PyTorch | 2.6.0+ |
| PyTorch Geometric | 2.7.0+ |
| GPU | NVIDIA CUDA 12.4+ |
| HGNN depth, hidden width | 2 layers, 64 |
| Dropout | 0.2 |
| Transaction input width | 6 |
| Relation channels | 29 stated; schema unresolved |

The report says “latest” for Polars and scikit-learn; no reproducible versions, hardware model, memory size, or package lock are supplied. These research environment claims do not override this repository’s dependency policy.

## 7. Evaluation and reported results — §§3.4–3.5, 4.3.5, 5.1.1–5.1.3

- Metrics: ROC AUC, Average Precision (AP), F1, recall, precision, accuracy; adversarial evaluation uses perturbed graphs. The report gives no test sample size, fraud count, decision threshold, confidence interval, repeated-run variance, attack budget, or baseline result table.
- Final AGAEP-trained HGNN test table (§5.1.1): **AUC 0.7526; AP 0.1765; F1 0.0982; recall 0.0549; precision 0.4675**. Narrative states accuracy **“.9653%”**, an ambiguous notation (possibly 0.9653 as a fraction, but unverified). Do not silently convert it.
- §3.2 claims **7–12% higher adversarial AUC** than vanilla HGNN, without baseline scores, attack settings, or supporting table. The results section does not report XGBoost or vanilla HGNN metrics.
- Top five EdgeTypeAttention weights (§5.1.2): `devtype→txn` **0.0354**, `p_email→txn` **0.0354**, `txn→card2` **0.0352**, `txn→devtype` **0.0351**, `device→txn` **0.0351**. These are generator attack weights; their interpretation as predictive feature importance is **not established** by a separate attribution study.

## 8. Research assumptions and limitations — §§3.3–3.5, 5.1, 6.1

- The report assumes shared cards, addresses, email domains, and devices reveal fraud rings. This is a modeling hypothesis, not a quantified causal or operational rule. Qualitative graph figures show clusters but give no sampling protocol, ground-truth ring labels, or blinded validation.
- The report describes forward-looking evaluation but does not document whether transaction graph edges, entity embeddings, normalization, fraud context, and labels were restricted to information available at each prediction time. Treat leakage control as **unverified**.
- No calibration, operating threshold/capacity, cost analysis, subgroup assessment, drift study, or production latency measurements are reported.

## 9. Resolve before implementation

1. **Schema:** 13 vs 14 entity types; 14 vs 15 total node types; exact 29th relation; full node/edge key and null-value rules (§§3.2.1, 3.3.2; Fig. 3).
2. **Features and split:** exact six transaction features/formulas; identity join; meaning of `TransactionDT`; split sizes and label maturity; temporal graph construction (§§3.3.1, 4.2.2).
3. **Architecture:** actual relation aggregation, activation/order, residual/normalization details, entity embedding sizes, real/fake head, attention network, candidate-edge generation, and ST estimator (§§3.2.1, 4.2–4.3).
4. **Optimization:** exact equations and coefficients for all losses, perturbation budget, sampling fanouts/batch size, optimizer, update schedule, seeds, and selection protocol (§§3.4, 4.3).
5. **Results:** §5.1.1 table’s recall **0.0549** conflicts with interpretation **11.84%**; precision **0.4675** conflicts with interpretation **37.32%**. Accuracy “.9653%” is ambiguous. The claimed **7–12%** adversarial AUC gain has no supporting comparison table. Obtain original experiment logs before treating these as reproducible results (§§3.2, 5.1.1, 6.1).
