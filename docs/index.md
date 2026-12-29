# Documentation

Start with the [project README](../README.md). This is an experimental fraud detection and investigation system, not an approved financial decisioning service.

## Choose a reading path

| Audience | Suggested path |
| --- | --- |
| Data science | [Temporal splitting](phase_3_temporal_splitting.md) → [feature contracts](phase_4a_feature_contracts.md) → [model comparison](phase_9bc_comparative_evaluation.md) → [frozen held-out evaluation](phase_9d_heldout_evaluation.md) |
| ML engineering | [Frozen inference bundle](phase_14_mlops_inference.md) → [backend contracts](phase_15_backend.md) → [dashboard](phase_16_dashboard.md) → [containers and delivery](phase_18_containers.md) → [serving optimization](phase_18_serving_optimization.md) |
| Model risk management | [Validation policy](project_validation_policy.md) → [decisions and open risks](technical_decision.md) → [comparison trade-offs](phase_9bc_comparative_evaluation.md) → [held-out failures](phase_9d_heldout_evaluation.md) → [closure and security risks](phase_18_closure.md) |

## Evidence and project boundaries

- [Portfolio evidence inventory](portfolio_evidence.md): sources, populations, measurement definitions and publication boundaries.
- [Architecture diagrams](architecture.md): system, ML pipeline, actual E4, inference sequence and container/delivery boundaries.
- [Model and serving results](portfolio_results.md): reproducible public charts, trade-offs and measurement limits.
- [Application gallery and walkthrough](application_gallery.md): all five real E4 pages and six graph modes, using invented operational data only.
- [Portfolio verification](portfolio_verification.md): deliverables, local checks, preservation and remaining evidence gates.
- [Project overview](project_overview.md): approved roadmap and phase boundaries.
- [Technical specification](technical_specification.md): implementation contracts; distinguish the standalone E4 checkpoint from the separate PyG architecture.
- [Technical decisions](technical_decision.md): observed decisions and unresolved choices.
- [Validation policy](project_validation_policy.md): provisional criteria and promotion requirements.

The frozen E4 candidate uses focal training, Platt calibration and a fixed threshold. XGBoost leads final-period average precision. E4 breached frozen held-out FPR and review-rate limits; all 15 model risks remain open.

## Data and modeling references

| Topic | Guides and educational notebooks |
| --- | --- |
| Data integrity and exploration | [Temporal split](phase_3_temporal_splitting.md), [EDA](phase_3b_eda.md), [EDA notebooks](../notebooks/eda/) |
| Point-in-time features | [Preprocessing architecture](phase_4a_preprocessing_architecture.md), [feature contracts](phase_4a_feature_contracts.md) |
| Tabular benchmark | [XGBoost comparison](phase_5e_xgboost_comparison.md), [DVC reproduction](phase_5f_xgboost_dvc.md), [modeling notebooks](../notebooks/modeling/) |
| Graph structure and time | [Graph architecture](phase_6a_graph_architecture.md), [temporal retrieval](phase_6e_temporal_validation.md), [portable graph](phase_6f_graph_pipeline.md) |
| Separate PyG implementation | [HGNN](phase_7b_hgnn_architecture.md), [leakage checks](phase_7c_minibatch_and_leakage.md), [AGAEP proposal](phase_8a_agaep_architecture.md), [adversarial updates](phase_8d_adversarial_training.md) |
| Actual standalone checkpoints | [Compatibility and provenance](phase_9a_local_inference.md), [comparison](phase_9bc_comparative_evaluation.md), [held-out scoring](phase_9d_heldout_evaluation.md) |

## Application and operations

- [Native local startup](local_application.md): existing private databases and authorized bundle.
- [Backend](phase_15_backend.md): authentication, one writer, SQL atomicity, idempotency, outbox and recovery.
- [Dashboard](phase_16_dashboard.md): five pages and six bounded graph modes.
- [Container startup, shutdown, backup and recovery](phase_18_containers.md).
- [Runtime dependencies and image measurements](phase_18_runtime_optimization.md).
- [Benchmark method](phase_18_benchmarking.md), [original measurements](phase_18_performance.md), [matched serving optimization](phase_18_serving_optimization.md).
- [Closure assessment](phase_18_closure.md): remaining security, hosted CI, architecture and deployment verification gates.
- [Engineering instructions](../AGENTS.md): scoped verification and owner sign-off.

## How to read historical documents

Phase reports describe the evidence available at that phase's completion. Later reports can supersede earlier pending-work statements. The README and this index describe the current portfolio scope; phase reports retain experiment history.

Phases 7E.3/7E.4/7F, formal Phases 10–13 and monitoring Phase 17 remain deferred. Policy and risk records are not completed independent validation, fairness certification or production approval. Cloud hosting and remote deployment have not been demonstrated.

Raw data, checkpoints and transaction-level evaluation files are private local prerequisites. No DVC remote distributes them. Public aggregate exports do not imply that a fresh checkout can reconstruct the original remote training run.
