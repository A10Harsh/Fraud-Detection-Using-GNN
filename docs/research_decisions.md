# Research decision register

The [reviewed specification](research_specification.md) is the source of report claims, interpretations and ambiguities. This register tracks decisions needed for development; it resolves none. **Every item below is OPEN; no implementation choice or experiment is approved.** Phase names describe workflow stages, not a newly approved numbered roadmap. Address each item before the first dependent implementation; later phases must retain its constraints.

## Decision and approval rule

Any implementation decision unsupported by the original report—including a library default, inferred equation, contradiction resolution or proposed enhancement—requires **experimental justification and explicit project-owner/user approval before adoption**. Documentation approval, a passing test, source-library documentation, or silence does not constitute approval of a research choice.

1. Record the report gap and exact specification locator, candidate choices, hypothesis, experiment plan and acceptance criteria before testing. Keep report-derived facts intact.
2. Run only explicitly authorized exploratory experiments, isolated from application code and approved baselines. Record data/split versions, code/configuration, seeds, environment, comparisons, results and limitations. Experiment authorization is not adoption approval. Structural choices may require integrity/gradient/leakage experiments; performance choices require controlled comparisons without tuning on the final test set.
3. Present the evidence and proposed choice for explicit approval. Record approver, date, approval reference, scope and conditions. Until both evidence and approval exist, dependent application code, configurations and training methodology remain blocked; independent work may continue.
4. Track `OPEN → PROPOSED → EVALUATED → APPROVED` or `REJECTED`. Preserve rejected alternatives and original contradictions. Approved departures remain labeled adaptations; approval does not establish faithful reproduction. Reopen affected decisions when source evidence or scope changes.

## Phase mapping

Specification section numbers below link each decision to source locators and detailed unknowns; the evidence column describes required future work, not completed experiments.

| ID | First phase; dependent phases | Unresolved scope (specification) | Evidence required before adoption |
| --- | --- | --- | --- |
| RD-01 | Data ingestion / preprocessing | Dataset/version and target; 400/401/393 feature counts; cardinalities; join key/type; duplicate/null handling; source-to-entity mapping (§§1–2) | Versioned data profile; join cardinality, missingness and identity integrity experiments |
| RD-02 | Preprocessing / feature engineering | Exact six features; amount transform; normalization fit scope; cyclic periods/time origin; categorical indicators/vocabularies (§§1–2) | Feature definitions and fit manifests; transform/availability checks and controlled feature comparisons |
| RD-03 | Graph construction | 14/15 node types, 13/14 entities, 28/29 relations, IP/email discrepancy; edge attributes, index maps, duplicates, missing associations, reverse coupling, visualization-only links (§2) | Complete typed schema; node/edge count reconciliation, direction, null and reverse-integrity experiments |
| RD-04 | Preprocessing / graph construction; training, evaluation, inference | `DT=180000` meaning; split/validation counts; label maturity; temporal graph/vocabulary rules; future-neighbor access and fraud-context label access (§§1, 4, 8) | Split manifests and event-time boundary/label-access experiments; explicit clean vs oracle-attack protocol |
| RD-05 | HGNN model development | Entity widths/init; aggregation, activation/order, normalization/residuals, flags/biases, sharing, isolated nodes; real/fake head/pooling vs fraud-only description (§3) | Source reconciliation; tensor/forward-pass checks and controlled architecture comparisons; retain Fig. 4 mismatch |
| RD-06 | AGAEP / EdgeTypeAttention development | Fraud-context definition/source/detachment and empty batches; attention/edge-score networks; relation order; candidate additions, probability/mask semantics, budget, validity and reverse coupling (§4) | Candidate/mask and empty-batch experiments; perturbation validity/budget checks and controlled attack comparisons |
| RD-07 | Adversarial model development; training | Exact ST surrogate and gradient path; message gating/degree normalization; losses, signs, targets, coefficients and Focal variant/weights (§§4–5) | G/attention gradient traces from D's objective, separate from regularizers; loss/gradient checks and controlled ablations |
| RD-08 | Training / sampling; evaluation | Stage/update/freeze schedule; robust weights, epochs, optimizers/LRs; fanouts/depth/batches, seed supervision, local/global IDs, balancing, stopping and checkpoints (§§5–6) | Reproducible schedule and sampling/ID experiments; leakage-safe tuning, convergence and repeated-seed comparisons |
| RD-09 | MLOps environment preparation; remote GPU training | Actual package/CUDA/hardware versions, determinism and memory requirements (§6) | Locked environment, device compatibility/repeatability runs and resource measurements |
| RD-10 | Evaluation / model risk validation | Metric contradictions and accuracy units; test prevalence/thresholds; AP definition; clean/attacked outputs; threat model; 7–12% claim; attention attribution and ring claims (§§7–8) | Original logs/predictions; metric recomputation, controlled attacks/baselines, uncertainty and attribution/ring validation |
| RD-11 | Baseline model development; evaluation | XGBoost feature set/objective/tuning and comparison protocol are project choices, absent from report (§7; model register) | Shared approved splits; leakage checks and reproducible baseline/tuning comparisons |
| RD-12 | Inference; graph updates, monitoring | Unseen/untrained entity handling, stable IDs and vocabulary updates; sampled/full-graph scoring, temporal serving and latency (§§3, 6, 8) | Unseen-entity and replay experiments; training/serving consistency and measured resource/latency evidence |
| RD-13 | Model risk / governance; monitoring, deployment | Calibration, operating capacity/cost, subgroup criteria, drift/rollback rules; UI risk/color explanations; H-GAT/streaming/API proposals are not established research behavior (§§7–9) | Scoped validation studies, operational replay and acceptance criteria; separate approval of each proposed extension |

## Record required for each proposed decision

Append under its ID: **status; owner; exact gap/source; candidates; hypothesis and acceptance criteria; authorized experiment reference; reproducible evidence/artifact links; outcome and limitations; proposed choice and affected phases; explicit approval (who/date/reference/scope); implementation trace after approval**. No completed approval fields exist yet. Split an ID into scoped sub-decisions when choices need different experiments or approvals; one approval never covers unrelated gaps.
