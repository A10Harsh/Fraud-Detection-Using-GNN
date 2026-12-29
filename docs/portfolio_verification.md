# Portfolio finalization verification

Verified locally on **2026-12-29**, on `docs/portfolio-finalization`. This documentation-only portfolio work does not promote E4, accept model/security risk or establish production capacity. See the [evidence inventory](portfolio_evidence.md) for claim provenance.

## Completed deliverables

| Deliverable | Public evidence |
| --- | --- |
| Recruiter-oriented README | [157-line README](../README.md), four actual application screenshots, balanced model/serving results and artifact-free quick start |
| Reading paths and reconciliation | [Documentation index](index.md); historical phase evidence retained with current scope/status clarified |
| Five architecture diagrams | [Architecture guide](architecture.md), editable Mermaid sources, accessible SVGs and renderer/hash manifest |
| Five reproducible chart pairs | [Results guide](portfolio_results.md), reviewed aggregate export, SVG/PNG outputs and source/generator/output hashes |
| Actual application demonstration | [Complete gallery](application_gallery.md), ten unedited captures covering five pages and all six graph modes |
| Repeatable isolated setup | [Demo helper](../scripts/portfolio_demo.py), 49 published invented inputs, separate database volumes and private file secrets |
| Local documentation verification | [Checker](../scripts/check_portfolio_docs.py), public link/anchor, asset, metric-population and provenance checks |

## Executed checks

- **24 focused tests passed**, zero skips: `tests/test_dashboard.py`, `tests/test_phase14_inference.py`, `tests/test_local_startup.py`. These cover the dashboard contracts, frozen inference behavior and native startup preservation; they are not the complete repository suite.
- Relative document/asset links and Markdown anchors resolve to public repository targets. All root-level `docs/*.md`, AGENTS.md and the README are below 250 lines. The README contains exactly four application screenshots.
- Five Mermaid/SVG pairs contain accessible descriptions and native text, without embedded scripts or HTML foreign objects. Five chart pairs and ten 2400 × 1500 application PNGs match their manifests.
- Chart and diagram regeneration produced identical manifests/output hashes on the same installed toolchain. This is not model/benchmark reproduction or a cross-platform rendering guarantee.
- Public aggregate values reconcile with five original local evaluation/benchmark reports. Comparison populations, separately selected thresholds, held-out breaches, concurrency regressions and scheduled-versus-HTTP latency remain explicit.
- Local light/dark Markdown previews loaded all seven README images without horizontal overflow. Actual hosted GitHub rendering has not been observed.
- Real browser verification exercised all five E4 pages and six populated graph modes. One actual CSV submission and its exact retry left **49 transactions / 31 recommendations**. All **83 graph nodes / 686 relationships** reconcile to the published invented inputs; no imported historical graph was present.
- Full isolated E4 stack recreation retained all 49 records and exact retry behavior. The separate public synthetic-rule stack passed existing container verification, including restart/duplicate checks and five-page/six-mode AppTest coverage. It was not presented as E4 evidence.
- All **43 frozen artifact hashes** and **306 original protected files** matched the initial baseline. Application code, training/runtime dependencies, DVC locks, thresholds and native startup scripts are unchanged.
- Original four container identities/states/images and all 68 original Docker volumes were preserved. The original local PostgreSQL still contained two transactions/two predictions at migration `0015_backend`. Both isolated demo stacks were stopped; their six new database volumes were retained.
- Public assets were visually reviewed and checked against locally available secret literals; none matched. No credentials, restricted dataset rows, private graph records or checkpoint contents are published.
- Scoped Ruff, pre-commit, Actionlint and Git whitespace checks passed. Hosted CI was not run by this documentation task.

Private logs, payload reconciliation, preservation baselines and preview images remain under ignored `artifacts/portfolio/`; they are intentionally not public evidence assets. Published manifests describe the bounded observations without embedding that private state.

## Repeat the focused verification

Use the existing locked environment; do not refresh dependencies or DVC outputs:

```bash
uv run --no-sync python scripts/check_portfolio_docs.py
uv run --no-sync pytest -q tests/test_dashboard.py tests/test_phase14_inference.py tests/test_local_startup.py
uv run --no-sync ruff check scripts/*portfolio*.py
uv run --no-sync ruff format --check scripts/*portfolio*.py
git diff --check
git diff --cached --check
```

The checker optionally accepts `--local-evidence` to compare private aggregate reports and `--private-baseline PATH` to verify an owner-held preservation baseline. These inputs are unavailable in a clean public checkout. Chart and diagram regeneration commands are in their linked guides; browser capture is repeatable through the gallery's workflow, not claimed to be pixel-deterministic.

## Remaining limitations and owner gates

- Existing PyVis 0.3.2 grouping overrides supplied node colors, making the current graph color legend unreliable. Captures retain the real renderer; use stored recommendation flags, shapes and relationship semantics. Application correction is outside this documentation scope.
- E4 remains experimental: XGBoost leads the final comparison period, held-out FPR/review-rate limits failed, all 15 model risks remain open, and formal Phases 10–13/17 and specified PyG training subphases remain deferred.
- The recorded 53 unfixed HIGH findings per application image remain unresolved. No fresh vulnerability scan, risk acceptance, image publication, remote rollout or rollback execution occurred here.
- Serving charts reuse short local ARM64 synthetic measurements. No new benchmark, long soak, production-cardinality, WAN/TLS or AMD64 capacity evidence was created. Original remote training provenance remains incomplete.
- The last recorded DVC assessment found 15 dependency-only stale stages. Neither `dvc repro`, `dvc commit` nor a lock refresh was run; full pipeline reproduction remains unestablished.
- Owner-wide tests/pre-commit/DVC review, hosted CI, GitHub protection settings and final public review remain separate sign-off steps under [AGENTS.md](../AGENTS.md). This branch is ready for owner documentation review, not production release. No push or merge was performed.
