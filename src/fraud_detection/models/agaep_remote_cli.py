"""Explicit E1/E3/E4 remote training command line with a full-run guard."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from fraud_detection.models.agaep_contract import AGAEPContractError
from fraud_detection.models.agaep_remote_training import (
    require_remote_limits,
    run_remote_agaep,
)
from fraud_detection.models.agaep_training_config import (
    load_agaep_training_config,
    validate_agaep_training_config,
)
from fraud_detection.models.hgnn_remote_training import run_remote_training
from fraud_detection.models.hgnn_training_config import (
    load_training_config,
    validate_training_config,
)


def main() -> None:
    """Execute one explicit E1/E3/E4 run; full data requires an opt-in flag."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("E1", "E3", "E4"), required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--e1-dir", type=Path)
    parser.add_argument(
        "--feature-variant", choices=("initial", "expanded"), default="expanded"
    )
    parser.add_argument(
        "--fanout-profile",
        choices=("fanout_5", "fanout_10", "fanout_20"),
        default="fanout_5",
    )
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), required=True)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--max-training-seeds", type=int)
    parser.add_argument("--max-validation-rows", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-full-training", action="store_true")
    args = parser.parse_args()
    require_remote_limits(
        args.max_training_seeds,
        args.max_validation_rows,
        allow_full_training=args.allow_full_training,
    )
    if args.experiment == "E1":
        if (args.output / "best.pt").exists() and not args.resume:
            raise AGAEPContractError("Existing E1 run requires --resume")
        settings = asdict(load_training_config(args.bundle))
        if args.settings:
            overrides = json.loads(args.settings.read_text())
            if not isinstance(overrides, dict) or set(overrides) - set(settings):
                raise AGAEPContractError("Unknown E1 training settings")
            settings.update(overrides)
        settings.update(
            feature_variant=args.feature_variant,
            fanout_profile=args.fanout_profile,
            device=args.device,
            seed_strategy="natural",
            loss="bce",
        )
        config = validate_training_config(
            {
                "version": 1,
                "status": "experimental_unselected",
                **settings,
                **{
                    key: value
                    for key in ("batch_size", "epochs")
                    if (value := getattr(args, key)) is not None
                },
            }
        )
        result = run_remote_training(
            args.bundle,
            args.output,
            config,
            max_training_seeds=args.max_training_seeds,
            max_validation_rows=args.max_validation_rows,
            resume=args.resume,
        )
    else:
        if args.e1_dir is None:
            raise AGAEPContractError("E3/E4 require --e1-dir")
        settings = asdict(load_agaep_training_config(args.bundle))
        if args.settings:
            overrides = json.loads(args.settings.read_text())
            if not isinstance(overrides, dict) or set(overrides) - set(settings):
                raise AGAEPContractError("Unknown AGAEP training settings")
            settings.update(overrides)
        settings.update(
            feature_variant=args.feature_variant,
            fanout_profile=args.fanout_profile,
            device=args.device,
            loss="bce" if args.experiment == "E3" else "focal",
        )
        settings.update(
            {
                key: value
                for key in ("batch_size", "epochs")
                if (value := getattr(args, key)) is not None
            }
        )
        config = validate_agaep_training_config(
            {
                "version": 1,
                "status": "experimental_unselected",
                **settings,
            }
        )
        result = run_remote_agaep(
            args.bundle,
            args.output,
            config,
            experiment=args.experiment,
            e1_directory=args.e1_dir,
            max_training_seeds=args.max_training_seeds,
            max_validation_rows=args.max_validation_rows,
            resume=args.resume,
            allow_full_training=args.allow_full_training,
        )
    print(json.dumps(result, indent=2))
