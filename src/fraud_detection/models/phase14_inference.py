"""Stateful, label-free scoring for the frozen experimental E4 candidate."""

from __future__ import annotations

import bisect
import math
from pathlib import Path

import numpy as np
import torch

from fraud_detection.models.phase9a_standalone import ENTITIES, FEATURES, StandaloneHGNN
from fraud_detection.models.phase9bc_metrics import apply_calibrator
from fraud_detection.models.phase14_bundle import InferenceData, load_bundle


def _missing(value: object) -> bool:
    return value is None or (
        isinstance(value, (float, np.floating)) and math.isnan(value)
    )


class E4InferenceEngine:
    """Keep frozen history and append scored observations in time order.

    Transactions sharing an offset must arrive in one ``score_batch`` call. The
    engine scores the entire tied group before adding any of it to history.
    A new engine begins with training plus validation observations, without labels.
    """

    def __init__(self, bundle: Path, *, model_version: str = "bundle-v1") -> None:
        torch.set_num_threads(1)
        self.model: StandaloneHGNN
        self.data: InferenceData
        self.model, self.data, self.config, vocab, self.history_cards = load_bundle(
            bundle
        )
        self.model_version = model_version
        self.rng = np.random.default_rng(self.config["inference"]["rng_seed"])
        self.history_times = self.data.offsets.tolist()
        self.features = [row for row in self.data.features]
        self.entity_ids = [row for row in self.data.entity_ids]
        self.dynamic_rows: list[dict[int, list[int]]] = [dict() for _ in ENTITIES]
        self.vocab = [
            {value: i for i, value in enumerate(vocab[kind])} for kind in ENTITIES
        ]
        self.card_times: dict[object, list[int]] = {}
        for card, offset in zip(self.history_cards, self.history_times, strict=True):
            if not _missing(card):
                self.card_times.setdefault(card, []).append(offset)
        self.seen_ids = set(map(int, self.data.transaction_ids))

    def _features(self, record: dict) -> np.ndarray:
        amount = record["TransactionAmt"]
        if (
            isinstance(amount, bool)
            or not isinstance(amount, (int, float, np.number))
            or _missing(amount)
            or not math.isfinite(float(amount))
            or amount < 0
        ):
            raise ValueError("TransactionAmt must be finite and nonnegative")
        fits = self.data.manifest["robust_fits"]

        def robust(name: str) -> float:
            value = record.get(name)
            median, scale = fits[name]["median"], fits[name]["scale"]
            if scale <= 0:
                raise ValueError(f"Invalid frozen robust scale: {name}")
            return 0.0 if _missing(value) else (float(value) - median) / scale

        offset = int(record["TransactionDT"])
        window = self.data.manifest["window_raw_units"]
        velocity = bisect.bisect_left(self.history_times, offset) - bisect.bisect_left(
            self.history_times, offset - window
        )
        card = record.get("card1")
        reuse = (
            0
            if _missing(card)
            else bisect.bisect_left(self.card_times.get(card, []), offset)
        )
        values = np.asarray(
            [
                math.log1p(float(amount)),
                float(bool(record["identity_available"])),
                robust("C1"),
                robust("D1"),
                robust("V13"),
                float(record.get("ProductCD") == "C"),
                float(_missing(record.get("V13"))),
                float(record.get("DeviceType") == "mobile"),
                float(velocity),
                float(reuse),
            ],
            dtype=np.float32,
        )
        if values.shape != (len(FEATURES),) or not np.isfinite(values).all():
            raise ValueError("Frozen transaction feature transform invalid")
        return values

    def _entities(self, record: dict) -> tuple[np.ndarray, dict[str, str]]:
        codes = np.full(len(ENTITIES), -1, dtype=np.int32)
        states = {}
        for j, kind in enumerate(ENTITIES):
            value = record.get(self.data.manifest["entities"][kind])
            if _missing(value):
                states[kind] = "missing"
            elif value in self.vocab[j]:
                codes[j] = self.vocab[j][value]
                states[kind] = "known"
            else:
                states[kind] = "unseen"
        return codes, states

    def _sample_batch(
        self, seed_features: list[np.ndarray], seed_codes: list[np.ndarray], offset: int
    ) -> tuple:
        """Use eligible prefixes and isolated seed components."""
        tx_features: list[np.ndarray] = []
        seed_positions: list[int] = []
        entity_ids: list[list[int]] = [[] for _ in ENTITIES]
        edges: list[list[tuple[int, int, int, int]]] = [[] for _ in ENTITIES]
        fanout = self.config["inference"]["fanout"]
        for component, (feature, codes) in enumerate(
            zip(seed_features, seed_codes, strict=True)
        ):
            local: dict[int, int] = {}
            seed_positions.append(len(tx_features))
            seed_local = len(tx_features)
            tx_features.append(feature)
            for j, entity_value in enumerate(codes):
                entity = int(entity_value)
                if entity < 0:
                    continue
                local_entity = len(entity_ids[j])
                entity_ids[j].append(entity)
                edges[j].append((seed_local, local_entity, component, 0))
                lo, hi = self.data.ptr[j][entity : entity + 2]
                base_count = int(
                    np.searchsorted(self.data.row_times[j][lo:hi], offset, side="left")
                )
                added = self.dynamic_rows[j].get(entity, [])
                # The indexed cutoff protects multi-hop retrieval if state is replayed.
                dynamic_count = bisect.bisect_left(
                    added, offset, key=lambda row: self.history_times[row]
                )
                available = base_count + dynamic_count
                if available == 0:
                    continue
                choices = self.rng.choice(
                    available, min(fanout, available), replace=False
                )
                for choice in choices:
                    row = (
                        int(self.data.rows[j][lo + choice])
                        if choice < base_count
                        else added[choice - base_count]
                    )
                    if row not in local:
                        local[row] = len(tx_features)
                        tx_features.append(self.features[row])
                    edges[j].append((local[row], local_entity, component, 1))
        return (
            torch.as_tensor(np.asarray(tx_features), dtype=torch.float32),
            torch.as_tensor(seed_positions),
            [torch.as_tensor(values, dtype=torch.long) for values in entity_ids],
            [
                torch.as_tensor(values, dtype=torch.long).reshape(-1, 4)
                for values in edges
            ],
        )

    def score_batch(self, records: list[dict]) -> list[dict]:
        """Score chronological complete tied groups, then update unlabeled history."""
        if not records:
            return []
        required = {
            "TransactionID",
            "TransactionDT",
            "TransactionAmt",
            "identity_available",
            "ProductCD",
            "C1",
            "D1",
            "V13",
            "DeviceType",
            *self.data.manifest["entities"].values(),
        }
        for row in records:
            absent = required - row.keys()
            if absent or "isFraud" in row:
                raise ValueError(
                    f"Invalid scoring columns; absent={sorted(absent)}, label forbidden"
                )
            if not isinstance(row["identity_available"], (bool, np.bool_)):
                raise ValueError("identity_available must be Boolean")
            if any(
                isinstance(row[name], bool)
                or not isinstance(row[name], (int, np.integer))
                for name in ("TransactionID", "TransactionDT")
            ):
                raise ValueError("TransactionID and raw TransactionDT must be integers")
        offsets = [int(row["TransactionDT"]) for row in records]
        ids = [int(row["TransactionID"]) for row in records]
        if (
            offsets[0] <= self.history_times[-1]
            or offsets != sorted(offsets)
            or len(ids) != len(set(ids))
            or self.seen_ids.intersection(ids)
        ):
            raise ValueError(
                "Transactions must be new, unique, chronological and later than history"
            )
        results = []
        start = 0
        while start < len(records):
            end = start + 1
            while end < len(records) and offsets[end] == offsets[start]:
                end += 1
            group = records[start:end]
            features = [self._features(row) for row in group]
            looked_up = [self._entities(row) for row in group]
            codes = [item[0] for item in looked_up]
            with torch.inference_mode():
                raw = self.model(
                    self._sample_batch(features, codes, offsets[start])
                ).numpy()
            probabilities = apply_calibrator(
                self.config["calibrator"], raw, 1 / (1 + np.exp(-np.clip(raw, -80, 80)))
            )
            for row, feature, code, lookup, score, probability in zip(
                group, features, codes, looked_up, raw, probabilities, strict=True
            ):
                results.append(
                    {
                        "TransactionID": int(row["TransactionID"]),
                        "TransactionDT": int(row["TransactionDT"]),
                        "raw_score": float(score),
                        "fraud_probability": float(probability),
                        "review_recommended": bool(
                            probability >= self.config["threshold"]
                        ),
                        "model_version": self.model_version,
                        "entity_status": lookup[1],
                    }
                )
                global_row = len(self.features)
                self.features.append(feature)
                self.entity_ids.append(code)
                self.history_times.append(int(row["TransactionDT"]))
                card = row.get("card1")
                if not _missing(card):
                    self.card_times.setdefault(card, []).append(
                        int(row["TransactionDT"])
                    )
                for j, entity_value in enumerate(code):
                    if entity_value >= 0:
                        self.dynamic_rows[j].setdefault(int(entity_value), []).append(
                            global_row
                        )
                self.seen_ids.add(int(row["TransactionID"]))
            start = end
        return results

    def score_one(self, record: dict) -> dict:
        """Score one transaction when its timestamp group is complete."""
        return self.score_batch([record])[0]
