"""Small request rollback journal without copying the frozen graph or model."""

from __future__ import annotations

from copy import deepcopy

from fraud_detection.models.phase14_inference import E4InferenceEngine


class StateJournal:
    """Record lengths only for card/entity histories touched by the incoming request."""

    def __init__(self, engine: E4InferenceEngine, records: list[dict]) -> None:
        self.engine = engine
        self.size = len(engine.features)
        self.rng = deepcopy(engine.rng.bit_generator.state)
        self.new_ids = {row["TransactionID"] for row in records} - engine.seen_ids
        cards = {row["card1"] for row in records if row["card1"] is not None}
        self.cards = {card: len(engine.card_times.get(card, [])) for card in cards}
        self.entities = {}
        for row in records:
            codes, _ = engine._entities(row)
            for j, code in enumerate(codes):
                if code >= 0:
                    self.entities[j, int(code)] = len(
                        engine.dynamic_rows[j].get(int(code), [])
                    )

    def restore(self) -> None:
        """Undo partial scoring after validation or database failure, including RNG."""
        engine = self.engine
        del engine.features[self.size :]
        del engine.entity_ids[self.size :]
        del engine.history_times[self.size :]
        engine.seen_ids.difference_update(self.new_ids)
        engine.rng.bit_generator.state = self.rng
        for card, length in self.cards.items():
            if length:
                del engine.card_times[card][length:]
            else:
                engine.card_times.pop(card, None)
        for (kind, code), length in self.entities.items():
            if length:
                del engine.dynamic_rows[kind][code][length:]
            else:
                engine.dynamic_rows[kind].pop(code, None)
