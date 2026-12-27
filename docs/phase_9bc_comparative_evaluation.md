# Phase 9B/9C — Chronological comparison and intended E4 candidate

## Scope and selection design

This phase uses the four verified, aligned 88,581-row Parquets in ignored `models/phase9a/full_validation/`. Phase 9A reproduced recorded full-validation AP/ROC within 1e-6. No model was retrained and no validation inference was repeated. The analysis checks source evidence, prediction hashes, ID/time/label alignment, chronology and score/probability consistency.

Complete raw-offset boundaries divide validation into three consecutive, nonoverlapping subsets of **29,527 rows each**: calibration fit (1,025 frauds; offsets 10,438,003–11,246,605), calibration/threshold choice (1,036 frauds; 11,246,665–12,192,842) and final comparison (981 frauds; 12,192,900–13,151,840). Tied timestamps remain together. Platt logistic scaling fits raw margins and isotonic regression fits original probabilities on the first subset. The middle subset chooses the lowest-Brier method and selects thresholds. The final subset is evaluated once without refitting or retuning.

The shared, **hypothetical** operating policy caps tuning-period FPR at 1% and review rate at 2%; the precision strategy requires at least 20% recall. F1, constrained recall, precision with the recall floor and cost are searched over every distinct middle-subset score. Illustrative cost is **5 units per reviewed alert plus 100 per missed fraud**, with no verified institutional cost basis. Minimum cost under the shared constraints sets the exported threshold. The `configs/models/phase9bc_evaluation.yaml` file makes these assumptions explicit. Accuracy and fixed 0.5 results remain diagnostic, not selection rules.

## Final validation comparison

All numbers below are on the **last 29,527 validation rows** using each model's selected middle-subset calibrator and threshold. E4 is the *intended* deployment candidate, not an approved production model.

| Model | Calibration | Threshold | AP | ROC-AUC | Brier | ECE | Precision | Recall | FPR | Review rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| XGBoost | Uncalibrated | 0.26168 | 0.29386 | 0.81908 | 0.02756 | 0.00757 | 0.4335 | 0.2691 | 0.01209 | 0.02063 |
| E1 HGNN | Platt | 0.24310 | 0.23078 | 0.79239 | 0.02857 | 0.00401 | 0.4292 | 0.2130 | 0.00974 | 0.01649 |
| E3 AGAEP BCE | Platt | 0.25991 | 0.25571 | 0.79925 | 0.02798 | 0.00477 | 0.4536 | 0.2192 | 0.00907 | 0.01605 |
| **E4 AGAEP Focal** | **Platt** | **0.22193** | **0.26293** | **0.79438** | **0.02785** | **0.00394** | **0.4714** | **0.2355** | **0.00907** | **0.01659** |

E4 detects **231/981** frauds with **259** false alerts (F1 **0.3141**) at its selected threshold. Its final AP is **0.03092 below XGBoost** and its ROC-AUC is **0.02470 below XGBoost**. E4 has higher precision and lower FPR at the independently selected thresholds, but XGBoost has higher recall, lower Brier score and lower illustrative final cost (**74,745 versus 77,450**). XGBoost's final FPR (**1.21%**) and review rate (**2.06%**) breach the constraints set on the middle subset. E4 remains within both. These trade-offs must be reported together; the final period cannot be used to retune either model.

E4's uncalibrated probabilities are weak: Brier is **0.05915** on the middle subset and **0.05884** on the final subset. Platt gives **0.02941** and **0.02785** respectively; isotonic gives **0.02958** on the middle subset. XGBoost stays uncalibrated because it has the lowest middle-subset Brier among its three options (**0.02713**). E4 has the lowest final ECE among these models, but ECE depends on the ten-bin choice. E4 has the strongest AP among graph models, while E3's final ROC-AUC is slightly higher. E4's focal-loss calibration need and XGBoost's ranking advantage remain material gaps.

## Artifacts, MLflow and manual held-out gate

The pipeline writes `summary.json`, `mlflow_runs.json`, `e4_frozen_inference.json` and its SHA-256 sidecar under ignored `models/phase9bc/evaluation/`. The frozen reference includes E4 best-checkpoint/archive hashes, train-only typed vocabulary and ten-feature contracts, strict-prior disconnected sampling settings, JSON-portable Platt coefficients, threshold, constraints and selection provenance. Its current SHA-256 is `8d73f4379189c08d8847efb6209d71a8b1a1b2c38b7f25d08b85389ca8615140`. Four comparative runs were appended to the existing local MLflow database with observed Phase 9A run IDs; no missing Kaggle Git or source MLflow identifiers were invented.

The separate `phase9bc_heldout` command has **not** been run. It requires the frozen JSON and exact SHA-256, an explicit `--execute-held-out` flag, a later-period E4 prediction Parquet, its matching inference-provenance JSON and the held-out split for alignment. It rejects the validation prediction file and any offset overlapping validation. Example for a future manually authorized run, after a separate approved scoring workflow produces the held-out predictions and provenance:

```bash
OMP_NUM_THREADS=1 .venv/bin/python -m fraud_detection.models.phase9bc_heldout \
  --execute-held-out \
  --config models/phase9bc/evaluation/e4_frozen_inference.json \
  --config-sha256 8d73f4379189c08d8847efb6209d71a8b1a1b2c38b7f25d08b85389ca8615140 \
  --predictions PATH_TO_E4_HELDOUT_PREDICTIONS.parquet \
  --prediction-provenance PATH_TO_E4_HELDOUT_PROVENANCE.json \
  --held-out-split data/splits/test.parquet \
  --output models/phase9bc/heldout_manual \
  --tracking-db models/phase9a/full_validation/mlflow.db
```

At Phase 9B/9C completion, held-out inference remained unavailable. [Phase 9D](phase_9d_heldout_evaluation.md) subsequently implemented and executed frozen held-out scoring and this guarded evaluation. The validation comparisons alone did not justify deployment. Repeated-seed stability, temporal stress testing, serving feature availability, calibration stability, operational costs and all **15 open model risks** still require review. E4 is not promoted.
