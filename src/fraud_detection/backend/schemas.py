"""Bounded API contracts; nullable source fields must be explicitly present."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Identifier = Annotated[int, Field(strict=True, ge=0, le=2**63 - 1)]
Number = Annotated[float, Field(allow_inf_nan=False, strict=True)]
Code = Annotated[int, Field(strict=True, ge=0, le=2**53)]
Text = Annotated[str, Field(strict=True, max_length=256)]


class TransactionInput(BaseModel):
    """Raw observable fields; labels and precomputed features are forbidden."""

    model_config = ConfigDict(extra="forbid", strict=True)
    TransactionID: Identifier
    TransactionDT: Identifier
    TransactionAmt: Annotated[Number, Field(ge=0, le=1e12)]
    identity_available: bool
    ProductCD: Text | None
    C1: Number | None
    D1: Number | None
    V13: Number | None
    DeviceType: Text | None
    card1: Code | None
    card2: Code | None
    card3: Code | None
    card4: Text | None
    card5: Code | None
    card6: Text | None
    addr1: Code | None
    addr2: Code | None
    P_emaildomain: Text | None
    R_emaildomain: Text | None
    DeviceInfo: Text | None
    id_30: Text | None
    id_31: Text | None


class SingleRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    transaction: TransactionInput
    timestamps_complete: Literal[True]


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    transactions: Annotated[list[TransactionInput], Field(min_length=1, max_length=256)]
    timestamps_complete: Literal[True]

    @model_validator(mode="after")
    def chronological_unique(self) -> BatchRequest:
        """Reject reordered or duplicated rows before any history is mutated."""
        offsets = [row.TransactionDT for row in self.transactions]
        identifiers = [row.TransactionID for row in self.transactions]
        if offsets != sorted(offsets) or len(set(identifiers)) != len(identifiers):
            raise ValueError("Transactions must be chronological with unique IDs")
        return self


class PredictionOutput(BaseModel):
    TransactionID: int
    TransactionDT: int
    raw_score: float
    fraud_probability: float
    review_recommended: bool
    model_version: str
    entity_status: dict[str, Literal["known", "missing", "unseen"]]


class PredictionResponse(BaseModel):
    predictions: list[PredictionOutput]
    status: Literal["experimental_portfolio_only"] = "experimental_portfolio_only"
