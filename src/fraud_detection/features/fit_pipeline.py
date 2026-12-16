"""Fit and serialize training-only numerical and categorical parameters."""

from __future__ import annotations

import hashlib
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

from fraud_detection.eda.access import repository_root
from fraud_detection.features.categorical import (
    fit_categorical,
    load_fitted_categorical,
    save_fitted_categorical,
)
from fraud_detection.features.contracts import load_contract
from fraud_detection.features.inventory import training_source
from fraud_detection.features.numerical import (
    fit_numerical,
    load_fitted_numerical,
    save_fitted_numerical,
)
from fraud_detection.features.preprocessing import load_preprocessing_plan
from fraud_detection.splitting.pipeline import sha256


def run_training_fit(root: Path) -> dict[str, Any]:
    """Fit once on manifest-matched train data and verify parameter readback."""
    started = time.perf_counter()
    contract_path = root / "configs/features/feature_contract.yaml"
    definitions = load_contract(contract_path)
    plan = load_preprocessing_plan(
        root / "configs/features/preprocessing.yaml", definitions
    )
    source, manifest, train_hash = training_source(root)
    contract_hash = hashlib.sha256(contract_path.read_bytes()).hexdigest()
    numerical_sources = {
        plan.candidates[name].source_columns[0]
        for model in ("xgboost", "hgnn", "agaep_hgnn")
        for name in plan.numerical["models"][model]["candidates"]
    }
    categorical_sources = tuple(plan.categorical["sources"])
    selected = sorted(numerical_sources | set(categorical_sources))
    frame = source.select(selected).collect()
    if frame.height != manifest["splits"]["train"]["transaction_count"]:
        raise ValueError("Training row count changed during preprocessing fit")
    numerical_dir = root / "artifacts/feature_engineering/numerical"
    numerical_hashes: dict[str, str] = {}
    for model in ("xgboost", "hgnn", "agaep_hgnn"):
        sources = tuple(
            plan.candidates[name].source_columns[0]
            for name in plan.numerical["models"][model]["candidates"]
        )
        fitted = fit_numerical(
            frame.select(sources),
            plan,
            model,
            split="train",
            actual_sha256=train_hash,
            manifest_train_sha256=manifest["splits"]["train"]["sha256"],
            contract_sha256=contract_hash,
        )
        path = numerical_dir / f"{model}_fitted.json"
        save_fitted_numerical(path, fitted)
        readback = load_fitted_numerical(
            path,
            plan,
            expected_train_sha256=train_hash,
            expected_contract_sha256=contract_hash,
        )
        if readback != fitted:
            raise ValueError(f"{model} numerical parameter readback changed")
        numerical_hashes[model] = sha256(path)
    categorical_path = (
        root / "artifacts/feature_engineering/categorical/fitted_categories.json"
    )
    category_fit = fit_categorical(
        frame.select(categorical_sources),
        plan,
        split="train",
        actual_sha256=train_hash,
        manifest_train_sha256=manifest["splits"]["train"]["sha256"],
        contract_sha256=contract_hash,
    )
    save_fitted_categorical(categorical_path, category_fit, plan)
    if (
        load_fitted_categorical(
            categorical_path,
            plan,
            expected_train_sha256=train_hash,
            expected_contract_sha256=contract_hash,
        )
        != category_fit
    ):
        raise ValueError("Categorical parameter readback changed")
    if sha256(root / "data/splits/train.parquet") != train_hash:
        raise ValueError("Training Parquet changed during preprocessing fit")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "training_sha256": train_hash,
        "numerical_artifact_sha256": numerical_hashes,
        "categorical_artifact_sha256": sha256(categorical_path),
        "runtime_seconds": round(time.perf_counter() - started, 3),
        "peak_rss_mb": round(
            peak / (1024 * 1024 if sys.platform == "darwin" else 1024), 1
        ),
    }


if __name__ == "__main__":
    print(json.dumps(run_training_fit(repository_root(Path.cwd())), sort_keys=True))
