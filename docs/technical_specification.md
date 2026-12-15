# Technical Specification

## 1. Scope

Develop three fraud detection models:

- XGBoost: tabular benchmark.
- HGNN: heterogeneous graph benchmark.
- AGAEP-HGNN: adversarially trained graph model.

The previous academic project provides the starting HGNN and AGAEP architecture. Improvements are permitted when supported by technical reasoning and controlled experiments.

## 2. Data Preparation

Use IEEE-CIS transaction and identity data.

- Join datasets using TransactionID while preserving transaction records.
- Validate schemas, uniqueness, cardinality, missingness and target integrity.
- Store processed datasets in Parquet format.
- Perform chronological train-validation-test splitting.
- Fit preprocessing transformations on training data only.
- Prevent future information from entering historical features.
- Version datasets, splits and transformations through DVC.

Verify TransactionDT semantics before defining temporal windows. Do not automatically reuse the previous project's split threshold of 180000.

## 3. Feature Engineering

### Transaction Features

The initial HGNN configuration uses six transaction features, including:

- Log-transformed transaction amount.
- Cyclical time encodings.
- Categorical indicators.

The complete six-feature contract must be finalized during Phase 4.

For sampled transaction nodes:

$$
X_{txn}\in\mathbb R^{N_{txn}\times6}
$$

Evaluate additional point-in-time features:

- Transaction velocity.
- Historical transaction frequency and amount statistics.
- Entity reuse frequency.
- Missing identity indicators.
- Historical graph statistics.

Track the original-dimension and expanded feature configurations separately.

### Entity Features

Entity nodes use learnable embeddings.

$$
E_t\in\mathbb R^{M_t\times d_t}
$$

Where M_t is entity vocabulary size and d_t is embedding dimension.

Maintain stable entity identifiers and define missing/unseen entity handling.

## 4. Heterogeneous Graph Construction

Represent graphs using PyTorch Geometric HeteroData.

| Category | Node types |
|---|---|
| Transaction | txn |
| Card | card1–card6 |
| Address | addr1, addr2 |
| Email | p_email, r_email |
| Device | device, devtype |
| Software | os, browser |

The initial proposed schema contains 15 node types: one transaction type and 14 entity types.

Construct forward and reverse relationships:

```python
("txn", "has_card1", "card1")
("card1", "rev_has_card1", "txn")
```

The proposed schema implies 28 directed relation types. Validate the final schema using actual data.

Do not introduce an artificial 29th relation to match the previous project's inconsistent relation count.

### Tensor Interfaces

| Component | Shape |
|---|---|
| Transaction features | N_txn × F |
| Entity embeddings | N_entity × d_entity |
| Relation edge indices | 2 × E_relation |
| Transaction labels | N_txn |

Use x_dict and edge_index_dict for heterogeneous message passing.

### Graph Integrity and Leakage

- Validate node indices, duplicate edges and reverse-edge consistency.
- Analyze node degree, connectivity and isolated nodes.
- Prevent future transactions and relationships from influencing historical representations.
- Maintain point-in-time graph snapshots or equivalent temporal sampling.
- Do not assume shared categorical values identify the same person or fraud ring.
- Define explicit handling for unseen entities and missing graph context.

## 5. XGBoost Benchmark

Train XGBoost using leakage-controlled tabular features.

- Evaluate appropriate class weighting.
- Optimize Average Precision.
- Calibrate predicted probabilities.
- Select operating thresholds using validation data.
- Compare models on the same temporal evaluation periods.
- Track predictive performance and computational efficiency.

Document differences in feature availability between tabular and graph models.

## 6. HGNN Architecture

### Initial Configuration

| Parameter | Value |
|---|---|
| Transaction input dimension | 6 |
| Hidden dimension | 64 |
| Transaction projection | Linear 6 → 64 |
| Graph convolution layers | 2 |
| Convolution operator | SAGEConv |
| Heterogeneous wrapper | HeteroConv |
| Neighbor aggregation | Mean |
| Residual connections | Enabled |
| Normalization | LayerNorm |
| Dropout | 0.2 |
| Classification head | Linear 64 → 1 |

These values define the initial academic-project-based architecture, not mandatory final hyperparameters.

### Architecture Flow

```text
Transaction Projection + Entity Embeddings
                   |
          HeteroConv Layer 1
                   |
          HeteroConv Layer 2
                   |
      Transaction Representation
                   |
        Linear Classification Head
                   |
               Fraud Logit
```

### GraphSAGE Message Passing

Reference mean aggregation:

$$
m_{v,r}=W_{r,root}h_v+
W_{r,nbr}\frac{1}{|\mathcal N_r(v)|}
\sum_{u\in\mathcal N_r(v)}h_u
$$

HeteroConv combines outputs from different relation types.

Within-relation neighbor aggregation and cross-relation aggregation are separate operations.

Two message-passing layers allow information exchange through transaction → entity → transaction paths.

### Classification

$$
z_v=W_oh_v+b_o,\qquad p_v=\sigma(z_v)
$$

The classification head returns logits during training and probabilities during inference.

Select activation, relation aggregation, initialization, embedding dimensions and layer ordering through documented technical decisions.

## 7. AGAEP Framework

Attention-Guided Adaptive Edge Perturbation trains the HGNN discriminator using original and controlled perturbed graphs.

### Components

| Component | Function |
|---|---|
| Generator | Produces controlled structural perturbations |
| Context encoder | Aggregates fraud-context embeddings |
| EdgeTypeAttention | Learns relation-specific weights |
| Perturbation mechanism | Applies valid graph modifications |
| Discriminator | Predicts fraud and learns robust representations |

### Fraud Context

For a nonempty fraud-context set F:

$$
c=\frac{1}{|F|}\sum_{i\in F}h_i
$$

Define context label availability, embedding detachment and empty-context handling.

Held-out labels must never be used during ordinary inference.

### EdgeTypeAttention

$$
a=f_\theta(c),\qquad
\alpha_r=\frac{e^{a_r}}{\sum_{q=1}^{R}e^{a_q}}
$$

R is the validated number of relation types.

Evaluate attention architecture and normalization. Attention weights are not automatically causal feature importance.

### Adaptive Perturbation

Use controlled offline perturbation experiments with documented graph constraints and perturbation budgets.

Reference Bernoulli sampling:

$$
m_e\sim\operatorname{Bernoulli}(p_e)
$$

Define candidate sets, probability functions, mask semantics and reverse-edge synchronization.

### Straight-Through Estimator

Reference surrogate:

$$
\widetilde m=\operatorname{stopgrad}(m-p)+p
$$

The forward value is discrete while the surrogate derivative with respect to p is one.

Boolean indexing of integer edge indices alone does not provide a differentiable Generator-to-discriminator path.

Standard SAGEConv does not directly support an edge-weight argument. Validate a compatible differentiable message-passing implementation before adversarial training.

### Gradient Verification

- Confirm Generator and attention parameters receive intended objective gradients.
- Check gradient finiteness and parameter updates.
- Preserve differentiation through the discriminator when its parameters are frozen.
- Monitor gradient norms and numerical stability.

Keep the Generator outside ordinary serving unless experiments establish a requirement.

## 8. Loss Functions

For binary target y and predicted probability p:

$$
p_t=yp+(1-y)(1-p)
$$

Binary cross-entropy:

$$
L_{BCE}=-\log(p_t)
$$

Alpha-balanced Focal Loss:

$$
L_{Focal}=-\alpha_t(1-p_t)^\gamma\log(p_t)
$$

Where alpha_t = alpha*y + (1-alpha)*(1-y).

Evaluate class weighting, alpha, gamma and reduction strategy.

Define Generator and discriminator objectives explicitly before implementation. Separate fraud classification and adversarial robustness objectives.

Do not introduce a real/fake classification head without a justified objective and architecture.

## 9. Training Strategy

1. Train XGBoost benchmark.
2. Train and evaluate supervised HGNN.
3. Initialize AGAEP Generator and discriminator.
4. Conduct controlled adversarial training.
5. Perform supervised fine-tuning.
6. Optimize model candidates.
7. Calibrate probabilities and select thresholds.
8. Freeze configurations and conduct final evaluation.

### Sampling

Use NeighborLoader for scalable subgraph training.

Compare natural and balanced seed-node sampling. Apply supervised loss to designated seed transactions, not incidental neighbor nodes.

Preserve natural class distributions during validation and testing.

Use global entity IDs for embedding lookup.

### Training Stability

- Monitor training and validation loss and Average Precision.
- Evaluate overfitting and underfitting.
- Assess dropout, weight decay and early stopping.
- Verify initialization and activation behavior.
- Monitor exploding and vanishing gradients.
- Detect non-finite losses and gradients.
- Track adversarial training stability separately.

## 10. Hyperparameter Optimization

Use Optuna and MLflow.

Evaluate:

- Learning rate, optimizer and weight decay.
- Hidden dimensions, dropout and embedding dimensions.
- Focal Loss parameters.
- Batch size and neighbor fanout.
- XGBoost depth, regularization and class weighting.
- Approved AGAEP optimization parameters.

Optimize using chronological validation data and predefined search budgets.

Evaluate sensitivity and repeated-seed stability. Never optimize using the final test dataset.

## 11. Model Evaluation

Compare discrimination, classification, calibration, business utility and computational efficiency.

Primary metrics include Average Precision, ROC-AUC, precision, recall, F1, FPR, Brier score and ECE.

Evaluate clean versus perturbed graphs, natural versus balanced sampling and appropriate ablations.

Use SHAP for XGBoost and compatible graph explainers/relation ablation for HGNN.

Validation requirements and acceptance thresholds are defined in model_validation_policy.md.

## 12. Production Requirements

- Version preprocessing, vocabularies, graph schemas and model artifacts.
- Implement FastAPI single/batch scoring and investigation endpoints.
- Use PostgreSQL for operational records and Neo4j for graph investigation.
- Maintain training-serving consistency and calibrated probability outputs.
- Define missing input, unseen entity and service failure behavior.
- Monitor data, prediction, graph and performance drift.
- Measure latency, throughput, memory and artifact size.
- Separate development, training and inference dependencies.
- Use remote GPUs for full training when required.
- Keep model serving independent of training-only infrastructure.

## 13. Technical References

- PyTorch and PyTorch Geometric documentation.
- GraphSAGE and heterogeneous message-passing documentation.
- Focal Loss for Dense Object Detection.
- XGBoost, Optuna, DVC and MLflow documentation.

Verify API compatibility against pinned dependency versions.

Track unresolved choices in technical_decisions.md. Report actual experimental results separately from proposed targets.