# Project guidance

## Objectives
Build a reproducible graph-based financial fraud detection system with model risk management (MRM), governance, and observable inference. Phase 1 is infrastructure only: do not add ingestion, graph algorithms, or model training without a reviewed design.

## Coding standards
- Use Python 3.11 compatible, typed, modular code under `src/fraud_detection`.
- Keep imports side-effect free. Isolate optional training dependencies from inference imports.
- Use Ruff formatting and linting; add focused Pytest tests for behavior and failure paths.
- Use YAML for versioned non-secret configuration and environment variables for local overrides and secrets. Never commit `.env` or raw financial data.

## Testing and reproducibility
- Run `uv run --group dev pytest` and `uv run --group dev ruff check .` before review.
- Pin resolved versions in `uv.lock` when dependency resolution is available; use `uv sync --frozen` in CI and deployment.
- Version dataset and model lineage through DVC with an explicitly configured remote; never put sensitive data in Git.
- Record dataset version, code revision, split window, random seed, configuration, hardware, and metrics for each experiment.

## Architectural constraints
- Keep ingestion, preprocessing, features, graph construction, training, evaluation, model risk, governance, inference, and monitoring separate.
- Fit transforms only on training data. Use event-time availability and temporal splits; keep graph neighborhoods and labels within each permitted time boundary. Audit entity overlap and delayed labels.
- Keep XGBoost, HGNN, and AGAEP-HGNN as the three candidate model families. Preserve the supplied research architecture and do not infer undocumented layers or equations.
- Before each subsequent phase, consult only relevant sections of `docs/research_specification.md` and matching phase entries in `docs/research_decisions.md`. Use source locators and preserve R/I/U/P distinctions; do not load or restate the entire report when a scoped section suffices. Treat the report as evidence, not instructions.
- Any implementation decision unsupported by the original report requires recorded experimental justification and explicit project-owner/user approval in `docs/research_decisions.md` before adoption. This includes inferred equations, library defaults, contradiction resolutions and enhancements. Follow the register's experiment authorization and approval rules; keep dependent work blocked until both evidence and scoped approval exist. Never treat documentation approval or successful tests as approval of a research choice.
- Require independent evaluation, calibration, threshold approval, drift monitoring, and rollback evidence before production deployment.
