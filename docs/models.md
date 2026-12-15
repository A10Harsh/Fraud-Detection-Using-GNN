# Candidate model register

The three finalized candidate families are **XGBoost**, **HGNN**, and **AGAEP-HGNN**. This document records their role without changing the original research design. No architecture or model has been implemented in Phase 1.

| Model | Intended input | Role | Architecture status |
| --- | --- | --- | --- |
| XGBoost | Point-in-time tabular transaction and entity features | Non-graph baseline | Tree ensemble; feature set, objective, tuning space, and threshold pending research specification |
| HGNN | Time-bounded heterogeneous entity and transaction graph | Graph candidate | Node/edge types, relation operators, layers, readout, and loss pending research specification |
| AGAEP-HGNN | Same approved time-bounded graph plus any research-specified inputs | Research candidate | Acronym expansion, exact modules, equations, and training procedure pending original paper/design |

## Research preservation gate

Before implementation, attach the original paper or design record, author/version, equations, graph schema, feature availability rules, training objective, and reference metrics. The acronym **AGAEP-HGNN** could not be verified from the repository or an exact-name public source search during setup. Do not substitute a similarly named published model or invent its components. Preserve a trace from each implemented module to the supplied source.

## Shared evaluation contract

Compare candidates on identical temporal holdouts and label maturity rules. Report PR-AUC, ROC-AUC, recall and precision at approved review capacity, calibration, false-positive cost, subgroup performance where lawful, and inference latency. Keep split construction and threshold selection separate from final test evaluation. Record data and code lineage, random seeds, and model approval decisions.
