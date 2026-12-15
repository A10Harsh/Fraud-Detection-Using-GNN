# Project Development Instructions

## 1. Project Context

Build a production-oriented graph-based financial fraud detection system using the IEEE-CIS dataset.

Finalized models:

- XGBoost.
- HGNN.
- AGAEP-HGNN.

The project extends a previous academic project. Exact reproduction is not required.

Follow the approved 18-phase development roadmap.

## 2. Documentation

Read only the documentation necessary for the current task.

| Document | Purpose |
|---|---|
| docs/project_overview.md | Architecture and development roadmap |
| docs/technical_specification.md | Model architecture and implementation requirements |
| docs/technical_decisions.md | Technical decisions and unresolved choices |
| docs/model_validation_policy.md | Risk controls and validation requirements |

Do not repeatedly read complete documentation when relevant sections are sufficient.

Do not duplicate documentation unnecessarily.

Keep each core Markdown documentation file below 250 lines.

## 3. Development Workflow

Before implementation:

1. Inspect repository structure and Git status.
2. Identify the current phase and its prerequisites.
3. Read relevant documentation sections.
4. Review existing configuration, interfaces and tests.
5. Create or use the appropriate feature branch.

During implementation:

- Work only within the requested phase.
- Preserve existing working functionality.
- Use modular and maintainable code.
- Reuse existing utilities where appropriate.
- Add relevant tests and update documentation.
- Avoid unrelated refactoring and unnecessary dependencies.

After implementation:

- Run relevant tests and code quality checks.
- Review changed files and Git diff.
- Report implementation results and remaining limitations.
- Commit completed work when requested.
- Do not merge branches without user authorization.

## Hybrid Development Approach

- Use notebooks for exploration, experiments, mathematical explanations, visualizations and interpretation.
- Use Python modules for reusable analysis, transformations, models, training, evaluation and production pipelines.
- Import reusable functions into notebooks; explain their logic and mathematical intuition in notebook Markdown.
- Test reusable functions with Pytest.
- Use DVC for production data lineage and pipelines, and MLflow for model experiments when development begins.
- Avoid unnecessary abstractions and premature automation.

## 4. Coding Standards

- Use Python and uv for dependency management.
- Follow Ruff formatting and linting rules.
- Use type hints and meaningful identifiers.
- Keep functions focused and reusable.
- Use docstrings for public modules, classes and functions.
- Avoid unnecessary abstractions.
- Use pathlib for filesystem operations.
- Use centralized configuration and structured logging.
- Avoid hardcoded paths, secrets and model parameters.
- Provide actionable error messages.

## 5. Project Structure

Maintain clear separation between:

- Data ingestion and validation.
- Preprocessing and feature engineering.
- Graph construction.
- Model training and optimization.
- Evaluation and model validation.
- Model governance.
- API and inference.
- Database integration.
- Dashboard and monitoring.
- Configuration, tests and documentation.

Respect the existing repository structure. Do not restructure established modules without justification.

## 6. Data and Leakage Controls

- Preserve immutable raw data.
- Validate input and output schemas.
- Use chronological train-validation-test splitting.
- Fit preprocessing on training data only.
- Compute historical features using point-in-time information.
- Prevent future graph nodes and edges from influencing historical predictions.
- Never use final test results for model tuning or threshold selection.
- Track data and pipeline lineage using DVC.
- Do not commit large datasets or model checkpoints directly to Git.

Use synthetic fixtures for automated tests where practical.

## 7. Model Development

- Maintain the finalized three-model scope.
- Compare models using consistent evaluation periods.
- Evaluate natural and balanced seed-node sampling for graph models.
- Preserve natural validation and test distributions.
- Track model experiments using MLflow.
- Use Optuna for controlled hyperparameter optimization.
- Verify Generator and discriminator gradient flow.
- Monitor overfitting, underfitting and numerical instability.
- Evaluate calibration, robustness and explainability.
- Record actual metrics separately from proposed targets.

Never invent experimental results or claim successful execution without evidence.

## 8. Technical Decisions

Make routine engineering decisions using sound reasoning and automated tests.

Document significant architectural and methodological decisions in technical_decisions.md.

Request approval before:

- Adding new model families.
- Changing major project scope.
- Adopting material architectural changes.
- Changing frozen evaluation criteria.
- Promoting models or accepting significant unresolved risks.
- Performing destructive repository operations.

Do not request approval for minor implementation details that can be safely resolved through established requirements.

## 9. Testing

Use Pytest for:

- Unit tests.
- Integration tests.
- Schema and data quality tests.
- Leakage prevention tests.
- Graph integrity tests.
- Model tensor and forward-pass tests.
- Gradient verification.
- Reproducibility checks.
- API and inference tests.
- Training-serving consistency tests.

Do not weaken or remove tests merely to make them pass.

## 10. MLOps and Reproducibility

- Use DVC for data and pipeline versioning.
- Use MLflow for experiment and model tracking.
- Version configurations, random seeds and artifacts.
- Record actual dependency and environment versions.
- Maintain reproducible training and inference interfaces.
- Keep model promotion separate from ordinary pipeline execution.

## 11. Computational Efficiency

The local development environment is macOS.

Use compatible remote GPU environments for computationally intensive graph training.

Maintain separate development, training and inference dependency groups.

- Avoid unnecessary heavy dependencies.
- Exclude notebooks, raw datasets and training-only components from inference containers.
- Exclude unnecessary CUDA libraries from CPU images.
- Use efficient data formats and lazy processing where appropriate.
- Benchmark memory, runtime, latency and artifact size.
- Containerize supporting services independently.

Do not introduce Kafka, Kubernetes, Spark, Airflow or other complex infrastructure without explicit approval.

## 12. Security and Privacy

- Store credentials in environment variables or approved secret stores.
- Never commit secrets or private connection strings.
- Validate API inputs.
- Use appropriate access controls.
- Avoid logging sensitive transaction or identity information.
- Validate downloaded artifacts and dependencies.
- Document operational failure behavior.

## 13. Verification Commands

Use the repository's configured commands, including where applicable:

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run pre-commit run --all-files
uv run dvc status
git diff --check
git status --short
```

Run phase-specific verification in addition to general checks.

Do not claim tests passed if they were skipped or could not execute.

## 14. Phase Completion Report

Provide a concise report containing:

- Phase and implementation summary.
- Files created or modified.
- Significant technical decisions.
- Tests and verification results.
- Actual experimental metrics, where applicable.
- Risks, blockers and remaining limitations.
- Branch and commit reference, if committed.
- Recommended next development phase.

Stop after the requested phase.

Do not automatically proceed to subsequent phases.
