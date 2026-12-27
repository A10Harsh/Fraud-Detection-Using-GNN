"""Guarded E1/E3/E4 execution over the existing verified Kaggle bundle."""

from __future__ import annotations

import json
import platform
import resource
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import polars as pl
import torch
import torch_geometric

from fraud_detection.graph.architecture import load_graph_architecture
from fraud_detection.graph.sampling import (
    TemporalNeighborSampler,
    load_sampling_profiles,
)
from fraud_detection.graph.serialization import load_portable_views
from fraud_detection.models.agaep_contract import AGAEPContractError, load_agaep_config
from fraud_detection.models.agaep_fit import fit_agaep
from fraud_detection.models.agaep_generator import EdgeTypeAttentionGenerator
from fraud_detection.models.agaep_training_config import (
    AGAEPTrainingConfig,
    validate_agaep_training_config,
)
from fraud_detection.models.hgnn import HGNN, load_hgnn_config
from fraud_detection.models.hgnn_remote_bundle import verify_remote_bundle
from fraud_detection.models.hgnn_remote_training import (
    load_remote_validation,
)
from fraud_detection.models.hgnn_training import select_device
from fraud_detection.splitting.pipeline import sha256


def require_remote_limits(
    training_seeds: int | None,
    validation_rows: int | None,
    *,
    allow_full_training: bool,
) -> None:
    """Fail closed unless both bounded limits or an explicit full-run flag exist."""
    if (training_seeds is None or validation_rows is None) and not allow_full_training:
        raise AGAEPContractError(
            "Specify both bounded limits or explicitly allow full training"
        )
    if (training_seeds is None) != (validation_rows is None):
        raise AGAEPContractError("Training and validation limits must be paired")
    if training_seeds is not None and (training_seeds < 2 or validation_rows < 2):
        raise AGAEPContractError("Bounded limits must contain at least two rows")


def _baseline_provenance(
    directory: Path,
    bundle_hash: str,
    config: AGAEPTrainingConfig,
    training_seeds: int | None,
    validation_rows: int | None,
) -> tuple[Path, str, dict[str, Any]]:
    """Verify that E1 used the same frozen data, features and sampled seed set."""
    path = directory / "best.pt"
    provenance_path = directory / "provenance.json"
    if not path.is_file() or not provenance_path.is_file():
        raise AGAEPContractError(
            "Preserved E1 best checkpoint or provenance is missing"
        )
    provenance = json.loads(provenance_path.read_text())
    baseline_config = provenance.get("config", {})
    if (
        provenance.get("bundle_manifest_sha256") != bundle_hash
        or baseline_config.get("feature_variant") != config.feature_variant
        or baseline_config.get("fanout_profile") != config.fanout_profile
        or baseline_config.get("hops") != config.hops
        or baseline_config.get("seed_strategy") != "natural"
        or provenance.get("bounded_training_seeds") != training_seeds
        or provenance.get("bounded_validation_rows") != validation_rows
    ):
        raise AGAEPContractError("E1 checkpoint data or sampling provenance changed")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not isinstance(state, dict)
        or state.get("schema_version") != 1
        or not isinstance(state.get("fingerprint"), str)
        or not state["fingerprint"]
        or state.get("best_epoch", 0) < 1
    ):
        raise AGAEPContractError("E1 checkpoint schema or selected epoch is invalid")
    return path, state["fingerprint"], provenance


def run_remote_agaep(
    root: Path,
    output: Path,
    config: AGAEPTrainingConfig,
    *,
    experiment: str,
    e1_directory: Path,
    max_training_seeds: int | None,
    max_validation_rows: int | None,
    resume: bool = False,
    allow_full_training: bool = False,
) -> dict[str, Any]:
    """Run E3 or optional E4; retain CPU graph storage and a separate E1 artifact."""
    require_remote_limits(
        max_training_seeds,
        max_validation_rows,
        allow_full_training=allow_full_training,
    )
    validate_agaep_training_config(
        {"version": 1, "status": "experimental_unselected", **asdict(config)}
    )
    if experiment not in {"E3", "E4"} or config.loss != (
        "bce" if experiment == "E3" else "focal"
    ):
        raise AGAEPContractError("E3 requires BCE; optional E4 requires Focal Loss")
    if output.resolve().is_relative_to(
        e1_directory.resolve()
    ) or e1_directory.resolve().is_relative_to(output.resolve()):
        raise AGAEPContractError("E1 and adversarial outputs must be separate")
    if (output / "best.pt").exists() and not resume:
        raise AGAEPContractError("Existing adversarial run requires --resume")
    started = time.perf_counter()
    remote_manifest = verify_remote_bundle(root)
    bundle_hash = sha256(root / "bundle_manifest.json")
    baseline_path, baseline_fingerprint, baseline = _baseline_provenance(
        e1_directory,
        bundle_hash,
        config,
        max_training_seeds,
        max_validation_rows,
    )
    baseline_hash = sha256(baseline_path)
    bundle = load_portable_views(root)
    architecture = load_graph_architecture(root)
    model_config = load_hgnn_config(root)
    sampler = TemporalNeighborSampler(
        bundle.temporal_index,
        load_sampling_profiles(root)[config.fanout_profile],
    )
    references = list(range(sampler.index.training_count))
    if max_training_seeds is not None:
        if max_training_seeds > len(references):
            raise AGAEPContractError("Training seed limit exceeds the graph")
        references = np.linspace(
            0, len(references) - 1, max_training_seeds, dtype=np.int64
        ).tolist()
    validation = load_remote_validation(
        root, bundle, config.feature_variant, max_validation_rows
    )
    if (
        torch.unique(bundle.labels[references]).numel() != 2
        or torch.unique(validation.labels).numel() != 2
    ):
        raise AGAEPContractError("Bounded training and validation need both classes")
    device = select_device(config.device)
    torch.manual_seed(config.random_seed)
    discriminator = HGNN(
        architecture,
        bundle.manifest["entity_counts"],
        len(validation.feature_names),
        model_config,
    )
    generator = EdgeTypeAttentionGenerator(architecture, load_agaep_config(root))
    fingerprint = ":".join(
        (
            remote_manifest["training_sha256"],
            remote_manifest["validation_sha256"],
            bundle_hash,
        )
    )
    source_root = Path(__file__).resolve().parents[3]
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=source_root, text=True
    ).strip()
    dirty = bool(
        subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=source_root, text=True
        ).strip()
    )
    output.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(output / 'mlflow.db').resolve()}")
    name = "phase8_agaep_remote"
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(
            name, artifact_location=(output / "mlflow_artifacts").resolve().as_uri()
        )
    mlflow.set_experiment(name)
    with mlflow.start_run(run_name=f"{experiment}_{config.feature_variant}") as run:
        mlflow.log_params(
            {
                **asdict(config),
                "experiment": experiment,
                "training_seeds": len(references),
                "validation_rows": validation.labels.numel(),
                "baseline_sha256": baseline_hash,
            }
        )
        mlflow.set_tags(
            {
                "scope": "remote_agaep_experiment_no_test_data",
                "experiment": experiment,
                "device": str(device),
                "git_commit": commit,
                "git_dirty": str(dirty),
                "python": platform.python_version(),
                "machine": platform.machine(),
                "torch": torch.__version__,
                "torch_geometric": torch_geometric.__version__,
                "e1_mlflow_run_id": baseline["mlflow_run_id"],
            }
        )
        provenance = {
            "experiment": experiment,
            "mlflow_run_id": run.info.run_id,
            "bundle_manifest_sha256": bundle_hash,
            "training_sha256": remote_manifest["training_sha256"],
            "validation_sha256": remote_manifest["validation_sha256"],
            "config": asdict(config),
            "model": asdict(model_config),
            "agaep_model": asdict(load_agaep_config(root)),
            "baseline_best_sha256": baseline_hash,
            "baseline_fingerprint": baseline_fingerprint,
            "baseline_mlflow_run_id": baseline["mlflow_run_id"],
            "bounded_training_seeds": max_training_seeds,
            "bounded_validation_rows": max_validation_rows,
            "git_commit": commit,
            "git_dirty": dirty,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "polars": pl.__version__,
            "torch": torch.__version__,
            "torch_geometric": torch_geometric.__version__,
        }
        (output / "provenance.json").write_text(
            json.dumps(provenance, indent=2, sort_keys=True) + "\n"
        )
        result = fit_agaep(
            discriminator,
            generator,
            sampler,
            architecture,
            bundle.manifest["entity_counts"],
            bundle.views[config.feature_variant]["txn"].x,
            bundle.labels,
            references,
            validation,
            config,
            output,
            fingerprint=fingerprint,
            supervised_checkpoint=None if resume else baseline_path,
            supervised_fingerprint=baseline_fingerprint,
            resume=resume,
        )
        if sha256(baseline_path) != baseline_hash:
            raise AGAEPContractError("Preserved E1 checkpoint changed during training")
        for record in result["history"]:
            step = int(record["epoch"])
            for split in ("train", "validation"):
                mlflow.log_metrics(
                    {
                        f"{split}_{key}": value
                        for key, value in record[split].items()
                        if type(value) in {int, float}
                    },
                    step=step,
                )
        for path in (
            result["best_checkpoint"],
            result["latest_checkpoint"],
            output / "history.json",
            output / "provenance.json",
        ):
            mlflow.log_artifact(str(path))
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        summary = {
            "experiment": experiment,
            "best_epoch": result["best_epoch"],
            "best_validation_ap": result["best_validation_ap"],
            "training_seeds": len(references),
            "validation_rows": validation.labels.numel(),
            "runtime_seconds": time.perf_counter() - started,
            "peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024,
            "mlflow_run_id": run.info.run_id,
            "device": str(device),
            "baseline_best_sha256": baseline_hash,
        }
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        mlflow.log_artifact(str(output / "summary.json"))
        return summary


if __name__ == "__main__":
    from fraud_detection.models.agaep_remote_cli import main

    main()
