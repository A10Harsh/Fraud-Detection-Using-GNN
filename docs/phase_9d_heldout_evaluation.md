# Phase 9D — Frozen E4 internal held-out scoring

The owner-authorized Phase 9D run scored all **88,581** internal held-out transactions using the [Phase 9B/C frozen E4 reference](phase_9bc_comparative_evaluation.md). Its SHA-256 remained `8d73f4379189c08d8847efb6209d71a8b1a1b2c38b7f25d08b85389ca8615140`; the best E4 checkpoint, preprocessing archive, manifest, training-only vocabularies, ten-feature order and selection prediction hash were verified before reading held-out features. No weights, Platt coefficients or threshold were changed.

The feature replay used frozen C1/D1/V13 robust fits and strictly earlier raw-offset velocity/card1 history. It recomputed the first **501,959** train-plus-validation history rows and matched their archived historical features exactly. The temporal index then appended held-out observations in offset order; later held-out seeds could see earlier held-out and validation observations, while tied/future rows were excluded. Each seed retained a disconnected graph view with fanout 5. Validation and held-out fraud labels were absent from feature preparation, entity lookup, graph sampling and scoring. Labels were attached only after logits were complete so the guarded evaluator could calculate metrics.

The run wrote ignored `models/phase9d/heldout/e4_heldout_predictions.parquet` (raw logits and probabilities), `e4_heldout_calibrated.parquet` (frozen Platt probabilities and decisions), provenance, runtime and evaluation JSON. The guarded evaluator checked prediction/split alignment, later offsets, frozen config and source hashes. CPU graph scoring took **16.71 s**, end-to-end scoring/evaluation **19.01 s**, and process peak RSS was **1,044.7 MiB** on the local M2. The held-out scorer used **0 validation labels** as model inputs. Local MLflow run `abd8e1d493ab44ae98d0e786a8e99c96` stores actual metrics and hashes.

## Frozen operating point and comparison

All threshold-dependent values use the previously frozen **0.22193047404289246** Platt probability threshold. The final-validation column is the untouched last 29,527 validation rows, not the full validation period.

| Metric | Final validation | Held-out | Provisional target | Held-out result |
|---|---:|---:|---:|---|
| AP | 0.26293 | **0.26739** | ≥ 0.40 | Below |
| ROC-AUC | 0.79438 | **0.76553** | ≥ 0.85 | Below |
| Precision | 0.47143 | **0.39939** | ≥ 0.50 | Below |
| Recall | 0.23547 | **0.25300** | ≥ 0.60 | Below |
| F1 | 0.31407 | **0.30977** | ≥ 0.55 | Below |
| FPR | 0.00907 | **0.01372** | ≤ 0.03 | Meets proposed target; breaches frozen 0.01 operating limit |
| Brier | 0.02785 | **0.02916** | Better than prevalence-only | Meets (baseline 0.03359) |
| ECE (10 bins) | 0.00394 | **0.00597** | ≤ 0.05 | Meets |
| Recall at 1% FPR | 0.23955 | **0.23743** | ≥ 0.40 | Below |

Held-out prevalence was **3.4804%** (3,083 frauds). The confusion matrix was **TN 84,325; FP 1,173; FN 2,303; TP 780**. Review rate was **2.2048%**, exceeding the frozen 2% operating limit. AP rose 0.00446 versus final validation, while ROC-AUC fell 0.02886, precision fell 0.07204 and FPR rose 0.00465. These are observations, not evidence that another threshold would be better. The provisional targets in [the validation policy](project_validation_policy.md) are engineering goals, not approved deployment criteria; most discrimination and coverage targets were missed.

Unseen training-vocabulary entities remained unlinked: for example, **8,068** held-out browser values and **1,210** card1 values were unseen. This is a limitation of the frozen graph contract, not a basis for adding entities after seeing outcomes. The observed temporal drop and breached operating limits require investigation in later validation work. E4 remains an **intended candidate, not promoted**; all **15 model risks** remain open. No recalibration, retuning, retraining or comprehensive stress testing occurred.

Manual reproducibility command from the repository root (re-executes the same frozen held-out run):

```bash
OMP_NUM_THREADS=1 MLFLOW_DISABLE_AGENT_HINT=1 MPLCONFIGDIR=/private/tmp/phase9d_mpl \
  .venv/bin/python -m fraud_detection.models.phase9d_scoring \
  --execute-held-out \
  --config-sha256 8d73f4379189c08d8847efb6209d71a8b1a1b2c38b7f25d08b85389ca8615140
```
