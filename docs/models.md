# Candidate model register

The three finalized candidate families are **XGBoost**, **HGNN**, and **AGAEP-HGNN**. This document records their role without changing the original research design. No architecture or model has been implemented in Phase 1.

| Model | Intended input | Role | Architecture status |
| --- | --- | --- | --- |
| XGBoost | Point-in-time tabular transaction and entity features | Project-selected non-graph baseline | Configuration is not supplied by the original report; decision RD-11 remains open |
| HGNN | Heterogeneous entity and transaction graph; temporal boundaries unresolved | Graph candidate | Report specifies two layers, width 64, SAGEConv mean aggregation and dropout 0.2; full architecture remains unresolved (specification §3) |
| AGAEP-HGNN | Heterogeneous graph with attention-guided structural perturbations | Research candidate | Attention-Guided Adaptive Edge Perturbation; generator, gradient path and objectives remain unresolved (specification §§4–5) |

## Research preservation gate

The supplied report is recorded in [the reviewed research specification](research_specification.md), including source identity, reported details, contradictions and reproduction blockers. Consult its relevant sections and the [research decision register](research_decisions.md) before dependent development. Unsupported implementation choices require experimental justification and explicit approval; no register item is approved. Preserve a trace from each implemented module to report evidence or an approved adaptation. Do not substitute similarly named published models or treat reference equations as recovered research code.

## Shared evaluation contract

These are project validation requirements, not evidence of experiments in the report: compare candidates on identical approved temporal holdouts and label maturity rules; report Average Precision (the report's named metric), ROC-AUC, recall and precision at approved review capacity, calibration, false-positive cost, subgroup performance where lawful, and inference latency. Any additional PR-AUC calculation must identify its definition separately from AP. Keep split construction and threshold selection separate from final test evaluation. Record data/code lineage, seeds and approval decisions; protocol choices remain subject to the decision register.
