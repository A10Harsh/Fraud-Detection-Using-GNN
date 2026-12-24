Project development instructions
Build a production-oriented fraud detection system using IEEE-CIS.
Follow the approved 18-phase roadmap. The model families are XGBoost, HGNN
and AGAEP-HGNN. The project extends an earlier academic project.
Exact reproduction is optional.
1. Work within the assigned phase
- Inspect the repository structure, current branch and Git status first.
- Identify the requested phase, prerequisites and relevant approval decisions.
- Read only the sections, configurations, interfaces and tests needed for the task.
- Use the appropriate feature branch. Preserve unrelated edits and stashes.
- Reuse existing utilities and implement the smallest change that meets the phase requirements.
- Update affected tests and documentation. Avoid unrelated refactoring and dependencies.
- Review the scoped diff and new files. Stop after the requested phase.
- Leave staging, commits, pushes, pull requests and merges to the owner unless explicitly requested.
  Authorization for one Git operation does not authorize the others.
2. Documentation
File	Consult for
docs/project_overview.md	Architecture, roadmap and phase boundaries
docs/technical_specification.md	Model design and implementation contracts
docs/technical_decision.md	Decisions, assumptions and unresolved choices
docs/project_validation_policy.md	Validation requirements and risk controls
Keep each core Markdown file, including this one, below 250 lines.
Link to existing explanations instead of duplicating them.
Record significant architectural and methodological choices in the decision register.
Distinguish observed results, proposed targets and unverified assumptions.
3. Python modules and educational notebooks
- Put reusable transformations, analysis, graph operations, training, evaluation
  and pipeline entry points in Python modules. Production pipelines must run without notebooks.
- For each major analytical or modeling subphase, create or update the relevant
  educational notebook. Skip notebooks for routine maintenance unless requested.
- Explain the objective and intuition before important cells. Introduce formulas
  and tensor shapes where useful. Start with a small example, then call the
  production functions on data authorized for that phase.
- Interpret outputs, limitations and practical implications. Avoid duplicating
  production logic or exposing sensitive rows in saved outputs.
- Execute affected notebooks from a fresh kernel in order. Save reviewed outputs
  and report any cells that could not run.
4. Readable code and comments
- Use Python, uv, type hints, descriptive names and the repository's Ruff rules.
- Add concise docstrings to public interfaces and complex functions. Document
  important inputs, outputs, shapes, units, side effects and failure cases as relevant.
- Comment on non-obvious reasoning as you write or modify code. Explain why a
  constraint matters, what assumption it protects or which failure it prevents.
- For graph operations, clarify edge direction, index namespaces and time cutoffs.
  For ML code, explain unusual transformations, loss terms and gradient handling.
- Document non-obvious configuration choices near their definitions.
- Remove stale comments. Skip comments that merely repeat a statement.
  Keep longer derivations and tutorials in notebooks.
- Apply these rules to changed code. Avoid repository-wide comment rewrites.
Example of a useful comment:
# Transactions at the same offset are scored together before history updates.
history = transactions.filter(pl.col("TransactionDT") < current_time)
5. Engineering boundaries
- Keep ingestion, features, graph construction, training, evaluation, governance,
  inference, storage, monitoring and dashboard responsibilities separate.
- Respect the existing package layout. Keep configuration, tests and docs easy to find.
- Prefer focused functions, explicit control flow, shallow conditions and composition.
  Use classes when state or lifecycle management warrants them.
- Apply KISS, DRY, SOLID and YAGNI pragmatically. Introduce abstractions at external
  boundaries only when they simplify change or testing. Use clear fraud-domain names.
- Treat 100–300 lines per module and 10–30 per function as guidelines.
  Review modules over 400 lines, functions over 50 lines and complexity over 10.
  Avoid splitting coherent logic solely to meet a number.
- Use pathlib, centralized configuration, structured logs and actionable errors.
  Keep machine-specific paths, secrets and model parameters out of source code.
6. Data integrity and leakage prevention
- Preserve immutable raw inputs and validate schemas, identifiers and row alignment.
- Use chronological train, validation and internal-test splits. Keep tied offsets together.
- Fit transformations and vocabularies on the applicable training window only.
  Refit independently within each temporal cross-validation fold.
- Use TransactionID for alignment and raw TransactionDT offsets for ordering.
  Do not infer calendar units or origin without evidence.
- Historical context must precede the prediction offset strictly. Score all tied
  transactions before updating history. Respect label availability at prediction time.
- Apply the same cutoff to every graph hop, including reverse edges and shared
  entity state. A train-only graph can still leak later training events.
- Keep fraud labels separate from input features and graph topology.
  Distinguish missing associations from unseen values.
- Use only datasets authorized for the current task. Keep internal and Kaggle
  test data untouched until the approved evaluation stage permits access.
- Never use final test results to select features, tune models or set thresholds.
- Keep conditional offline eligibility separate from production approval.
  Document evidence of prediction-time availability before serving.
7. Model development and risk
- Compare models on consistent periods with natural validation and test prevalence.
- Evaluate natural and balanced seed-node sampling for graph models.
- Use MLflow for experiments and Optuna for controlled, budgeted optimization.
- Monitor overfitting, underfitting and numerical stability. Verify generator and
  discriminator gradient paths, including the path from perturbations to the loss.
- Evaluate calibration, robustness, explainability and temporal generalization
  according to the validation policy.
- Report measured metrics with their split, configuration and applicable threshold.
  Never invent results or infer production readiness from an offline comparison.
- Keep risks open until evidence and the required approval support closure.
8. Decisions requiring owner approval
Resolve routine implementation details within existing contracts. Ask before:
- Adding model families or materially changing architecture or project scope.
- Changing methodology, frozen evaluation criteria, feature approvals or data access.
- Introducing major dependencies, infrastructure or destructive repository operations.
- Promoting a model or accepting significant unresolved risk.
9. Verification responsibilities
Codex during implementation
- Write or update focused Pytest tests for changed behavior. Run the smallest
  relevant set, including affected integration paths. Use synthetic fixtures where practical.
- Cover relevant failure modes such as leakage, schema mismatches, index errors,
  tensor shapes, gradients, artifact reproducibility and training-serving parity.
- Check affected artifacts or pipeline stages when the task changes them.
  Routine changes do not require full-data reproduction.
- Diagnose failures and rerun affected checks after fixes. Never weaken tests to pass.
- Keep successful command output brief. Report the command, result and actionable failures.
- Leave repository-wide checks to the owner unless explicitly asked to run them.
  Identify any additional phase-specific checks still required.
Owner before final sign-off
Run the following from the repository root with the required locked dependency
groups already installed. The commands use the existing environment.
uv run --no-sync pytest -q
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync pre-commit run --all-files
uv run --no-sync dvc status
git diff --check
git diff --cached --check
git status --short
Review new files and any edits made by hooks. Rerun affected checks after changes.
Investigate unexpected DVC changes before refreshing the lockfile.
DVC status alone does not establish that outputs reproduce.
GitHub Actions
Run configured CPU-only CI checks on eligible pushes and pull requests.
Keep CI data-free using synthetic fixtures. Report hosted results only when observed.
Distinguish focused verification, owner checks and CI in completion reports.
Mark unexecuted checks as pending, skipped or blocked, with the reason.
10. MLOps and compute
- Track datasets, pipeline dependencies and reproducible outputs with DVC.
  Record configurations, seeds, dependency versions, artifact hashes and environment details.
- Keep volatile runtime measurements separate from deterministic outputs.
- Use Apple Silicon ARM64 CPU for local development on the MacBook Air M2.
  Use compatible remote NVIDIA CUDA environments for intensive graph training.
- Prefer lazy Polars operations and bounded memory use. Avoid repeated scans,
  whole-table Python conversions and quadratic graph operations.
- Measure runtime, peak memory, artifact size and inference latency where relevant.
- Separate development, training and inference dependencies. Keep notebooks,
  raw data and training-only libraries out of inference images. Keep CUDA out of CPU images.
- Introduce FastAPI, PostgreSQL, Neo4j, Streamlit, Docker and CI extensions
  only in their roadmap phases. Containerize supporting services independently.
- Defer deployment automation to its approved phase. Keep model promotion explicit.
- Require approval for Kafka, Kubernetes, Spark, Airflow or comparable infrastructure.
11. Security and privacy
- Use environment variables or approved secret stores. Never commit credentials,
  private connection strings, datasets, checkpoints or generated experiment databases.
- Validate API inputs, downloaded artifacts and dependencies. Apply access controls.
- Keep sensitive transaction and identity information out of logs and tracked outputs.
- Document operational failures, fallback behavior and recovery where relevant.
12. Completion report
Report the phase, changes, affected files and significant decisions concisely.
Include focused test and notebook results, measured metrics if applicable,
limitations, pending owner checks and observed CI status.
Give the branch and commit only when verified. Identify the next phase without starting it.