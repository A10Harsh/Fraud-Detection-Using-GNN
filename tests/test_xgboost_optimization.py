"""Data-free temporal fold, search contract and Optuna lifecycle checks."""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from shutil import copyfile

import mlflow
import numpy as np
import optuna
import polars as pl
import pytest
import yaml

from fraud_detection.features.assembly import (
    AssembledFeatures,
    load_model_feature_config,
)
from fraud_detection.features.contracts import load_contract
from fraud_detection.features.historical import (
    _digest,
    load_historical_config,
    transform_historical,
)
from fraud_detection.features.preprocessing import load_preprocessing_plan
from fraud_detection.models.optimization import (
    _objective,
    _study,
    load_optimization_config,
    selected_rounds,
    training_config,
)
from fraud_detection.models.temporal_cv import (
    TemporalFold,
    expanding_boundaries,
    prepare_temporal_folds,
)
from fraud_detection.models.xgboost import (
    XGBoostTrainingError,
    load_xgboost_config,
    train_xgboost,
)
from fraud_detection.splitting.pipeline import sha256

ROOT = Path(__file__).resolve().parents[1]
PLAN = load_preprocessing_plan(
    ROOT / "configs/features/preprocessing.yaml",
    load_contract(ROOT / "configs/features/feature_contract.yaml"),
)
SPEC = load_model_feature_config(ROOT / "configs/features/model_features.yaml", PLAN)[
    "xgboost_expanded"
]


def _features(first_id: int, rows: int = 30) -> tuple[AssembledFeatures, np.ndarray]:
    labels = np.array([int(index % 5 == 0) for index in range(rows)])
    values = {}
    for column, name in enumerate(SPEC.candidates):
        if name in PLAN.models["xgboost"]["categorical"]:
            values[name] = pl.Series(
                name, [3 + index % 3 for index in range(rows)], dtype=pl.Int32
            )
        else:
            values[name] = pl.Series(
                name,
                [float(index % 7 + column + labels[index]) for index in range(rows)],
                dtype=pl.Float64,
            )
    features = AssembledFeatures(
        pl.Series("TransactionID", list(range(first_id, first_id + rows))),
        pl.DataFrame(values),
        tuple(
            "c" if name in PLAN.models["xgboost"]["categorical"] else "q"
            for name in SPEC.candidates
        ),
        pl.DataFrame(),
    )
    return features, labels


def _folds() -> list[TemporalFold]:
    result = []
    for number in range(1, 4):
        train, train_labels = _features(100 * number)
        evaluation, eval_labels = _features(1000 + 100 * number)
        result.append(
            TemporalFold(
                number,
                30,
                60,
                number * 10,
                number * 10 + 1,
                "a" * 64,
                train,
                train_labels,
                evaluation,
                eval_labels,
            )
        )
    return result


def test_expanding_boundaries_keep_timestamp_groups() -> None:
    offsets = pl.Series("TransactionDT", [index // 3 for index in range(30)])
    boundaries = expanding_boundaries(offsets)
    assert boundaries == ((12, 18), (18, 24), (24, 30))
    assert all(offsets[start - 1] < offsets[start] for start, _ in boundaries)
    with pytest.raises(XGBoostTrainingError, match="sorted"):
        expanding_boundaries(pl.Series("TransactionDT", [2, 1] * 15))
    with pytest.raises(XGBoostTrainingError, match="three expanding folds"):
        expanding_boundaries(pl.Series("TransactionDT", [1] * 30))


def test_fold_preprocessing_and_history_use_only_past_rows(tmp_path: Path) -> None:
    for name in ("feature_contract", "preprocessing", "historical", "model_features"):
        target = tmp_path / "configs/features" / f"{name}.yaml"
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(ROOT / "configs/features" / f"{name}.yaml", target)
    rows = 60
    frame = pl.DataFrame(
        {
            "TransactionID": list(range(1, rows + 1)),
            "TransactionDT": [index // 3 for index in range(rows)],
            "isFraud": [int(index % 5 == 0) for index in range(rows)],
            "TransactionAmt": [float(10 + index % 7) for index in range(rows)],
            "C1": [1.0] * rows,
            "D1": [2.0] * rows,
            "V13": [3.0] * rows,
            "identity_available": [True] * rows,
            "ProductCD": ["C"] * rows,
            "card1": [100 if index < 24 else 999 for index in range(rows)],
            "card2": [200] * rows,
            "addr1": [300] * rows,
            "P_emaildomain": ["example.com"] * rows,
            "R_emaildomain": ["example.com"] * rows,
            "DeviceType": ["mobile"] * rows,
            "DeviceInfo": ["phone"] * rows,
        }
    )
    train_path = tmp_path / "data/splits/train.parquet"
    train_path.parent.mkdir(parents=True)
    frame.write_parquet(train_path)
    (tmp_path / "params.yaml").write_text(
        yaml.safe_dump({"temporal_split": {"output_dir": "data/splits"}})
    )
    (train_path.parent / "split_metrics.json").write_text(
        json.dumps(
            {
                "splits": {
                    "train": {
                        "sha256": sha256(train_path),
                        "transaction_count": rows,
                    }
                }
            }
        )
    )
    historical_config = load_historical_config(
        tmp_path / "configs/features/historical.yaml",
        PLAN,
        load_contract(tmp_path / "configs/features/feature_contract.yaml"),
    )
    history, _ = transform_historical(
        frame.select(
            "TransactionID",
            "TransactionDT",
            "TransactionAmt",
            "card1",
            "card2",
            "DeviceType",
        ),
        historical_config,
    )
    history_path = (
        tmp_path
        / "artifacts/feature_engineering/historical/historical_features.parquet"
    )
    history_path.parent.mkdir(parents=True)
    history.write_parquet(history_path)
    (history_path.parent / "historical_metrics.json").write_text(
        json.dumps(
            {
                "training_sha256": sha256(train_path),
                "artifact_sha256": sha256(history_path),
                "config_sha256": _digest(historical_config),
            }
        )
    )
    folds, _, _ = prepare_temporal_folds(tmp_path)
    assert [(fold.train_end, fold.eval_end) for fold in folds] == [
        (24, 36),
        (36, 48),
        (48, 60),
    ]
    assert folds[0].evaluation.values["card1_code"][0] == 1  # unseen
    assert folds[1].evaluation.values["card1_code"][0] == 2  # rare
    assert folds[2].evaluation.values["card1_code"][0] >= 3  # train-fitted
    assert folds[0].evaluation.values["card1_reuse_prior"][:3].to_list() == [
        0.0,
        0.0,
        0.0,
    ]


def test_config_round_rule_and_relative_fold_weight(tmp_path: Path) -> None:
    config = load_optimization_config(ROOT / "configs/models/xgboost_optimization.yaml")
    assert config.pilot_trials == 5 and config.total_trials == 30
    assert (
        selected_rounds(
            [{"best_iteration": 11}, {"best_iteration": 7}, {"best_iteration": 9}]
        )
        == 10
    )
    initial = load_xgboost_config(ROOT / "configs/models/xgboost.yaml")
    params = {
        "max_depth": 3,
        "learning_rate": 0.1,
        "min_child_weight": 1.0,
        "subsample": 1.0,
        "colsample_bytree": 1.0,
        "gamma": 0.0,
        "reg_alpha": 1e-5,
        "reg_lambda": 1.0,
    }
    model_config = training_config(initial, params, 12, None)
    features, labels = _features(1)
    unweighted = train_xgboost(
        features, labels, SPEC, PLAN, model_config, positive_weight_fraction=0.0
    )
    weighted = train_xgboost(
        features, labels, SPEC, PLAN, model_config, positive_weight_fraction=0.5
    )
    assert unweighted.scale_pos_weight is None
    assert weighted.scale_pos_weight == pytest.approx(1 + 0.5 * (24 / 6 - 1))
    with pytest.raises(XGBoostTrainingError, match="Positive weight fraction"):
        train_xgboost(
            features,
            labels,
            SPEC,
            PLAN,
            model_config,
            positive_weight_fraction=1.1,
        )
    raw = yaml.safe_load(
        (ROOT / "configs/models/xgboost_optimization.yaml").read_text()
    )
    raw["search_space"]["gamma"] = [0, 10]
    path = tmp_path / "changed.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(XGBoostTrainingError, match="contract changed"):
        load_optimization_config(path)


def test_optuna_objective_pruning_mlflow_and_resume(tmp_path: Path) -> None:
    config = load_optimization_config(ROOT / "configs/models/xgboost_optimization.yaml")
    initial = load_xgboost_config(ROOT / "configs/models/xgboost.yaml")
    short = type(config)(config.seed, 5, 30, 12, 3, config.search_space)
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'mlflow.db').resolve()}")
    mlflow.set_experiment("synthetic_phase5d")
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.NopPruner(),
    )
    with mlflow.start_run():
        trial = study.ask()
        score = _objective(trial, _folds(), initial, short, SPEC, PLAN)
        study.tell(trial, score)
    completed = study.best_trial
    fold_results = completed.user_attrs["fold_results"]
    assert len(fold_results) == 3
    assert score == pytest.approx(
        statistics.mean(item["evaluation_ap"] for item in fold_results)
    )
    run = mlflow.tracking.MlflowClient().get_run(completed.user_attrs["mlflow_run_id"])
    assert run.data.metrics["mean_fold_ap"] == pytest.approx(score)
    pruned_study = optuna.create_study(
        direction="maximize", pruner=optuna.pruners.ThresholdPruner(upper=0.0)
    )
    with mlflow.start_run():
        with pytest.raises(optuna.TrialPruned):
            _objective(pruned_study.ask(), _folds(), initial, short, SPEC, PLAN)
    root = tmp_path / "resume"
    (root / "configs/models").mkdir(parents=True)
    (root / "configs/models/xgboost_optimization.yaml").write_bytes(
        (ROOT / "configs/models/xgboost_optimization.yaml").read_bytes()
    )
    first = _study(root, config, "b" * 64)
    first.optimize(lambda trial: trial.suggest_float("x", 0, 1), n_trials=1)
    resumed = _study(root, config, "b" * 64)
    assert resumed.study_name == first.study_name
    assert len(resumed.trials) == len(first.trials)
    with pytest.raises(XGBoostTrainingError, match="Resumed study"):
        _study(root, config, "c" * 64)
