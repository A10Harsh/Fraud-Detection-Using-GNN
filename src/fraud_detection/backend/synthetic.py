"""Data-free serving harness for public demos, never an E4 performance claim."""

from __future__ import annotations

import numpy as np
import torch

from fraud_detection.models.phase9a_standalone import ENTITIES, FEATURES
from fraud_detection.models.phase14_bundle import InferenceData
from fraud_detection.models.phase14_inference import E4InferenceEngine

SOURCE_COLUMNS = dict(
    zip(
        ENTITIES,
        (
            "card1",
            "card2",
            "card3",
            "card4",
            "card5",
            "card6",
            "addr1",
            "addr2",
            "P_emaildomain",
            "R_emaildomain",
            "DeviceInfo",
            "DeviceType",
            "id_30",
            "id_31",
        ),
        strict=True,
    )
)


class SyntheticRule(torch.nn.Module):
    """Handwritten amount rule; no trained weights, labels or restricted data."""

    def forward(self, batch: tuple) -> torch.Tensor:
        return batch[0][batch[1], 0] - 4.0


def synthetic_engine() -> E4InferenceEngine:
    """Reuse temporal/history plumbing with two invented baseline observations.

    This intentionally bypasses the frozen loader only in explicit synthetic mode.
    Its unique version/hash prevents mixing demo records with a private E4 stream.
    """
    engine = E4InferenceEngine.__new__(E4InferenceEngine)
    codes = np.full((2, len(ENTITIES)), -1, dtype=np.int32)
    codes[:, 0] = 0
    engine.data = InferenceData(
        {
            "train_rows": 2,
            "validation_rows": 0,
            "window_raw_units": 10,
            "entities": SOURCE_COLUMNS,
            "features": list(FEATURES),
            "robust_fits": {
                key: {"median": 0, "scale": 1} for key in ("C1", "D1", "V13")
            },
        },
        "synthetic",
        np.zeros((2, 10), dtype=np.float32),
        np.array([1, 2], dtype=np.int64),
        np.array([1, 2], dtype=np.int64),
        codes,
        (np.array([0, 2], dtype=np.int64),)
        + tuple(np.array([0], dtype=np.int64) for _ in ENTITIES[1:]),
        (np.array([0, 1], dtype=np.int32),)
        + tuple(np.array([], dtype=np.int32) for _ in ENTITIES[1:]),
        (np.array([1, 2], dtype=np.int64),)
        + tuple(np.array([], dtype=np.int64) for _ in ENTITIES[1:]),
    )
    engine.model = SyntheticRule()
    engine.config = {
        "inference": {"fanout": 5},
        "calibrator": {"method": "platt", "coefficient": 1, "intercept": 0},
        "threshold": 0.5,
    }
    engine.model_version = "SyntheticDemo/v1"
    engine.rng = np.random.default_rng(1041)
    engine.history_times = [1, 2]
    engine.history_cards = [1000, 1000]
    engine.features = list(engine.data.features)
    engine.entity_ids = list(codes)
    engine.dynamic_rows = [dict() for _ in ENTITIES]
    engine.vocab = [{1000: 0}] + [dict() for _ in ENTITIES[1:]]
    engine.card_times = {1000: [1, 2]}
    engine.seen_ids = {1, 2}
    return engine
