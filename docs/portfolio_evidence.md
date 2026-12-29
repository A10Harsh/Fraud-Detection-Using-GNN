# Portfolio evidence inventory

Evidence reviewed on **2026-12-29**. Published figures use recorded observations, not new model selection or performance experiments. The public [aggregate metrics](assets/data/portfolio-metrics.json) contain source-file SHA-256 values and sufficient data to regenerate portfolio charts without private predictions or datasets.

## Claim register

| Claim | Evidence | Qualification |
| --- | --- | --- |
| Chronological development and tied-group isolation | [Split contract](phase_3_temporal_splitting.md), `src/fraud_detection/splitting/`, strict-prior sampling/inference tests | Raw TransactionDT offsets have no asserted calendar origin or units. |
| Train-only preprocessing and typed graph vocabularies | [Feature contracts](phase_4a_feature_contracts.md), [graph contracts](phase_6a_graph_architecture.md) | Conditional offline eligibility does not establish production feature availability. |
| Four-model comparison | `models/phase9bc/evaluation/summary.json`; [report](phase_9bc_comparative_evaluation.md) | Same last 29,527 validation rows, 981 frauds; calibrators and thresholds selected on earlier subsets. |
| Frozen E4 held-out evaluation | `models/phase9d/heldout/evaluation/metrics.json`; [report](phase_9d_heldout_evaluation.md) | Separate 88,581-row period; no new threshold or calibration fitting. |
| Actual E4 architecture | `phase9a_standalone.py`, bundle `model_config.json`, archived executed Kaggle notebook; [compatibility report](phase_9a_local_inference.md) | Standalone relation updates and embedding indices are incompatible with the separate PyG implementation. |
| Frozen calibration and model integrity | [Phase 14](phase_14_mlops_inference.md), recorded closure integrity check | Frozen threshold 0.22193047404289246; last closure check matched all 43 artifact hashes. |
| Five pages / six graph modes | Dashboard source and [Phase 16](phase_16_dashboard.md) | Review recommendations are not confirmed fraud; bounded connected groups are not verified fraud rings. |
| Atomic persistence and recovery | Backend service/outbox/graph modules; [closure tests](phase_18_closure.md) | One inference writer; PostgreSQL is authoritative; Neo4j is eventually consistent investigation state. |
| Serving improvements and regressions | Matched `before` / `after-coalesced-matched` results; [report](phase_18_serving_optimization.md) | Same narrow synthetic workload and resource caps; fixed run order and uncontrolled host state. |
| Local offered-load bound | `after-coalesced-capacity/results.json`; [report](phase_18_serving_optimization.md) | Highest tested passing rate is 160/s for 30 s; 200/s failed the latency criterion. Not a production guarantee. |
| Image dependency reduction | [Runtime optimization](phase_18_runtime_optimization.md) | API content bytes decreased 28%; startup/latency did not improve in those single observations. |
| CI/CD configuration | [CI workflow](../.github/workflows/ci.yml), [manual deployment workflow](../.github/workflows/deploy.yml) | Configuration is not evidence of a successful hosted run, image publication or remote rollout. |

## Populations must remain separate

1. **Full validation:** 88,581 rows; earlier recorded benchmark results are not the final comparison subset.
2. **Calibration fit:** first 29,527 validation rows; 1,025 frauds.
3. **Calibration/threshold selection:** middle 29,527 rows; 1,036 frauds.
4. **Final comparison:** last 29,527 validation rows; 981 frauds. XGBoost AP 0.29386 exceeds E4 AP 0.26293.
5. **Internal held-out:** 88,581 later rows; 3,083 frauds. E4 AP 0.26739 and ROC-AUC 0.76553; FPR 1.372% and review rate 2.205% breach frozen 1%/2% operating limits.
6. **Application demonstration:** invented operational inputs only; displayed recommendations are not measured classification performance.
7. **Serving benchmark:** deterministic synthetic rows, predominantly one known card and missing associations; timings are not representative population accuracy or production capacity.

Precision/recall comparisons use each model's independently selected operating point. The operating limits and alert/miss cost assumptions are hypothetical, not an institution-approved policy. Held-out results were not used to retune the frozen candidate.

## Serving measurement definitions

Recorded on 2026-12-28 on a MacBook Air M2, Linux ARM64 Docker. API limit: 2 CPU/2 GiB; Neo4j: 1 CPU/1 GiB; PostgreSQL: 1 CPU/512 MiB. Ten warm-ups; 50 samples per batch; five requests per concurrent client; 30-second offered-load windows.

- HTTP scoring latency includes API validation, serialized inference and authoritative SQL persistence. Asynchronous graph projection completes separately.
- Scheduled-arrival latency additionally includes producer backlog. The provisional P95 target is 100 ms under the specified workload.
- Passing offered-load criterion also requires successful requests, elapsed work ≤105% of the window and final graph drain ≤5 s.
- Expected temporal HTTP 409 responses protect chronology and are counted separately from infrastructure failures/timeouts.
- Persistence spans Python binding/JSON/projection preparation and SQL commit; it is not isolated database wire time.
- Stage timings overlap: `score_ms` includes preprocessing/extraction/forward work, and `service_ms` includes persistence. Charts must not sum overlapping spans.
- Cgroup memory peaks include startup/page cache. CPU means include idle/drain periods; 100% means one logical CPU. Different total durations limit causal comparisons.
- HTTP burst transaction throughput excludes graph drain and is distinct from sustained single-request throughput.

Single-row mean/P99 and concurrent P95 regressed after optimization. The small sequential P95 change is not a statistically established improvement. No long soak, randomized repeated trials, TLS/WAN load or AMD64 runtime measurement supports production capacity claims.

## Architecture and publication boundaries

The served E4 model is the standalone focal-trained discriminator: ten input features, width 64, two explicit heterogeneous layers and 14 entity embedding tables. Its generator is training-only. Clean serving uses no generator perturbation; frozen Platt calibration follows the logit. The PyG SAGEConv/HeteroConv implementation is separate and remains experimental.

Model graph extraction uses indexed in-memory temporal history from the private bundle and committed operational events. It does **not** query Neo4j to construct inference neighborhoods. Neo4j stores an investigation projection; shared attributes do not establish a person or fraud ring.

The original executed Kaggle notebook is archived locally; an authenticated source-training Git commit and original MLflow run ID are unavailable. Later local verification proves stated compatibility/parity, not complete remote training provenance. Do not invent missing identifiers or an exact academic reproduction claim.

Public assets may contain aggregate metrics, source hashes, invented demonstration inputs and actual screenshots of those inputs. Do not publish raw IEEE-CIS rows, private graph views, checkpoints, bundle contents, secret values, machine paths or transaction-level evaluation files.

## Open risk disclosures

- All 15 model risks remain open. E4 is not promoted; formal validation/governance Phases 10–13 and monitoring Phase 17 are deferred, alongside PyG Phases 7E.3/7E.4/7F.
- Last recorded application-image scans: 53 unfixed HIGH findings per image, 16 distinct CVEs, zero CRITICAL/fixable HIGH. Mitigations are not risk acceptance; refresh scans before release.
- Last read-only DVC assessment: 15 dependency-only stale stages, no changed outputs. No `dvc repro` or lock refresh is authorized by portfolio work.
- Protected GitHub environments, hosted CI outcomes, signed provenance, HTTPS/identity controls and remote rollback execution remain separate evidence gates.

See [closure assessment](phase_18_closure.md) for the dated verification record and [validation policy](project_validation_policy.md) for promotion requirements. No portfolio chart, demonstration or screenshot closes these risks.
