"""Rules-only scoring under a strict pre-authorisation request contract.

This scorer is separate from the retrospective PaySim v1 feature/model pipeline. It uses
only the initiation payload and a prior-event velocity snapshot. Its score is a heuristic
queue-priority score, not a calibrated probability of fraud.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from .schemas import Decision, RiskResult, RuleHit, TxnType
from .state import VelocitySnapshot


class PreAuthTransaction(BaseModel):
    """Facts available when a payment is initiated.

    `available_balance` must come from an authoritative, sufficiently fresh ledger
    snapshot. PaySim's `oldbalanceOrg` is only a dataset proxy for this field.
    """

    model_config = ConfigDict(extra="forbid")

    transaction_id: str | None = Field(default=None, min_length=1, max_length=128)
    step: int = Field(ge=0, description="Event-time step used for deterministic replay.")
    type: TxnType
    amount: float = Field(ge=0, allow_inf_nan=False)
    nameOrig: str = Field(min_length=1, max_length=64)
    available_balance: float = Field(ge=0, allow_inf_nan=False)
    nameDest: str = Field(min_length=1, max_length=64)


RulePredicate = Callable[[PreAuthTransaction, VelocitySnapshot, float], bool]


@dataclass(frozen=True)
class PreAuthRule:
    code: str
    description: str
    points: float
    predicate: RulePredicate


def _high_risk_type(
    txn: PreAuthTransaction, velocity: VelocitySnapshot, threshold: float
) -> bool:
    return txn.type in (TxnType.TRANSFER, TxnType.CASH_OUT)


def _high_amount(
    txn: PreAuthTransaction, velocity: VelocitySnapshot, threshold: float
) -> bool:
    return txn.amount >= threshold


def _exceeds_available_balance(
    txn: PreAuthTransaction, velocity: VelocitySnapshot, threshold: float
) -> bool:
    return txn.type != TxnType.CASH_IN and txn.amount > txn.available_balance


def _near_total_depletion(
    txn: PreAuthTransaction, velocity: VelocitySnapshot, threshold: float
) -> bool:
    return (
        txn.type != TxnType.CASH_IN
        and txn.available_balance > 0
        and txn.amount / txn.available_balance >= 0.95
    )


def _origin_velocity(
    txn: PreAuthTransaction, velocity: VelocitySnapshot, threshold: float
) -> bool:
    return velocity.orig_txn_count >= 3


def _destination_velocity(
    txn: PreAuthTransaction, velocity: VelocitySnapshot, threshold: float
) -> bool:
    return velocity.dest_inbound_count >= 5


PREAUTH_RULES: tuple[PreAuthRule, ...] = (
    PreAuthRule(
        "P001",
        "High-risk transaction type (TRANSFER / CASH_OUT)",
        15,
        _high_risk_type,
    ),
    PreAuthRule(
        "P002",
        "Amount at or above the configured high-value threshold",
        15,
        _high_amount,
    ),
    PreAuthRule(
        "P003",
        "Requested debit exceeds available origin balance",
        30,
        _exceeds_available_balance,
    ),
    PreAuthRule(
        "P004",
        "Requested debit consumes at least 95% of available balance",
        20,
        _near_total_depletion,
    ),
    PreAuthRule(
        "P005",
        "Origin has at least three prior transactions in the velocity window",
        10,
        _origin_velocity,
    ),
    PreAuthRule(
        "P006",
        "Destination has at least five prior inbound transactions in the velocity window",
        15,
        _destination_velocity,
    ),
)


def preauth_rulebook() -> list[dict[str, object]]:
    """Return stable rule metadata for clients and analyst tooling."""
    return [
        {"code": rule.code, "description": rule.description, "points": rule.points}
        for rule in PREAUTH_RULES
    ]


def score_preauth(
    txn: PreAuthTransaction,
    velocity: VelocitySnapshot,
    *,
    review_threshold: float = 0.5,
    block_threshold: float = 0.8,
    high_amount_threshold: float = 200_000.0,
) -> RiskResult:
    """Score one initiation request using only pre-event facts and prior velocity."""
    if not (0 <= review_threshold <= block_threshold <= 1):
        raise ValueError("thresholds must satisfy 0 <= review <= block <= 1")
    if not math.isfinite(high_amount_threshold) or high_amount_threshold < 0:
        raise ValueError("high_amount_threshold must be finite and non-negative")

    started = time.perf_counter()
    hits = [
        RuleHit(code=rule.code, description=rule.description, points=rule.points)
        for rule in PREAUTH_RULES
        if rule.predicate(txn, velocity, high_amount_threshold)
    ]
    risk = round(min(sum(hit.points for hit in hits), 100.0) / 100.0, 6)
    decision = (
        Decision.BLOCK
        if risk >= block_threshold
        else Decision.REVIEW
        if risk >= review_threshold
        else Decision.APPROVE
    )
    return RiskResult(
        transaction_id=txn.transaction_id,
        risk_score=risk,
        decision=decision,
        rules_score=risk,
        model_score=None,
        reasons=[f"{hit.code}: {hit.description}" for hit in hits],
        rule_hits=hits,
        top_features=[],
        model_version="preauth-rules-v2.1",
        latency_ms=round((time.perf_counter() - started) * 1000, 3),
    )
