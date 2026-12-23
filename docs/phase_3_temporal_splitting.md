# Phase 3A: chronological split contract

The DVC `temporal_split` stage reads only `data/interim/train_merged.parquet`. It writes three compressed Parquet files and `data/splits/split_metrics.json`. The original Kaggle test dataset remains separate and unlabelled. Raw and generated data remain outside Git; DVC records their lineage. No DVC remote is configured.

## Boundary method

`TransactionDT` is treated as relative elapsed time, not as a Unix timestamp. Its external origin and units still need verification before calendar-based windows are defined.

1. Count transactions for each distinct `TransactionDT`, sorted ascending.
2. Compute cumulative counts. Among cuts leaving at least two timestamp groups afterward, select the train cut whose cumulative count is closest to `total_rows × train_proportion`.
3. Among later cuts leaving at least one test group, select the validation cut closest to `total_rows × (train_proportion + validation_proportion)`.
4. Break equal-distance ties toward the earlier timestamp. Assign whole timestamp groups to one split, then sort each artifact by `(TransactionDT, TransactionID)`.

The algorithm does not inspect labels or model results. Actual proportions can differ from targets when a timestamp group straddles a target. A split fails if it has no rows or only one target class; boundaries are not retuned to fix its class mix. Chronological splitting represents future-use evaluation more faithfully than random stratification, which mixes earlier and later transactions.

## Integrity gates

The stage requires the original typed ID, time, label and identity indicator columns. It rejects missing mandatory values, duplicate IDs, non-binary labels, changed schemas, incomplete row or fraud-count reconciliation, identity-count changes, ID overlap, missing classes, and non-strict time separation. All output rows come from the labelled input by filtering and sorting; no features or labels are transformed. The manifest records counts, prevalence, relative time ranges, actual proportions, identity availability, artifact sizes and SHA-256 checksums.

## Leakage and access policy

- Fit preprocessing and encoders only on the chronological train split. Use training data for comprehensive EDA and hypothesis testing.
- Use validation data for model and hyperparameter selection. Reserve separate chronological validation subsets for calibration and threshold selection when feasible; this stage does not create those subsets.
- Lock the internal chronological test split for final evaluation. Do not inspect its metadata to choose features, thresholds, boundaries or models. The local artifact is not technically access controlled, so later model stages must enforce this policy.
- Do not rebalance validation or test. Balanced seed-node sampling is permitted only during graph training.
- Compute velocity, entity aggregates, transaction statistics and graph neighborhoods using information available at prediction time. A recurring entity across periods is not itself leakage; future edges, nodes or values used for an earlier prediction are.

## Reproduction

```bash
uv sync --group dev --group ingestion
dvc repro -s temporal_split
dvc status
dvc repro -f --single-item temporal_split
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

Forced reproduction should preserve the Parquet SHA-256 values in `split_metrics.json`; runtime and peak RSS can vary. The stage avoids a redundant full-size development copy, scans Parquet lazily, and writes Zstandard output through Polars streaming sinks. Sorting still requires significant working memory. Phase 3A temporal splitting is complete. The roadmap's Phase 3 EDA and statistics scope was completed separately in Phase 3B with ten verified notebooks; the earlier numbering discrepancy is resolved. Phase 4 is feature engineering and preprocessing, with the 15 identified EDA model risks still open.
