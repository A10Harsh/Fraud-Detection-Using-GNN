# Graph-Based Financial Fraud Detection

Phase 1 foundation for a financial fraud detection system comparing **XGBoost**, **HGNN**, and **AGAEP-HGNN** with model risk management and MLOps. No data pipeline, graph construction, training, or inference service is implemented yet.

## Architecture

`src/fraud_detection/` separates `ingestion`, `preprocessing`, `features`, `graph`, `training`, `evaluation`, `model_risk`, `governance`, `inference`, and `monitoring`. Shared `config.py`, `logging.py`, and `errors.py` provide configuration, JSON logs, and typed application failures. Model contracts and provenance are in [docs/models.md](docs/models.md).

The intended path is event-time data → validated preprocessing → point-in-time features → graph snapshot → candidate training → independent evaluation and MRM review → approved inference → monitoring. Every stage must retain dataset, code, and configuration lineage. Temporal separation, feature availability, and graph-edge cutoffs are required to avoid leakage.

## Local setup (macOS)

1. Install Python 3.11 and [uv](https://docs.astral.sh/uv/).
2. Run `uv sync --group dev` (once `uv.lock` is generated, use `uv sync --frozen --group dev`).
3. Copy `.env.example` to `.env` and set local values. The file is ignored by Git; no code auto-loads it.
4. Run `uv run --group dev pytest`, `uv run --group dev ruff check .`, and `uv run --group dev ruff format --check .`.
5. Run `uv run --group dev pre-commit install` for local hooks.

For training, use `uv sync --group training` on the target machine. GPU builds of PyTorch and graph libraries must follow the matching CUDA driver and wheel instructions for that machine; the base package and inference group do not import training libraries. DVC is in the development group. Configure an authenticated DVC remote before tracking datasets or artifacts. Do not commit raw data or credentials.

## Current status

Phase 1 establishes package boundaries, configuration, logging, error types, tooling, a resolved `uv.lock`, and smoke tests. The supplied original report has now been reviewed in [the research specification](docs/research_specification.md). Faithful reproduction remains blocked by documented ambiguities. The [research decision register](docs/research_decisions.md) maps them to development phases and requires experimental justification plus explicit approval for unsupported implementation choices. No research decisions have been approved.
