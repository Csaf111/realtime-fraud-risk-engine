"""Shared reporting for a flag / don't-flag policy against known fraud labels.

Every offline evaluator (training, threshold selection, alert budgets, the temporal
holdout, the promotion gate and the PaySim replay) follows the same rules, defined here
once:

* A rate is never reported without the counts behind it, so a reader can see that a
  precision of 1.0 came from 2 alerts rather than 2,000.
* A rate whose denominator is zero is undefined and reported as ``None`` (JSON ``null``),
  never ``0.0``: "nothing was flagged" and "everything flagged was wrong" are different
  findings, and only the second is a precision of zero.
* A configured share of a count ("review 7% of 100 payments") is worked out on the decimal
  the operator wrote, not on its binary approximation. In floats ``100 * 0.07`` is slightly
  more than 7, so rounding up would report 8 alerts, and ``100 * 0.29`` is slightly less
  than 29, so rounding down would report 28.

Evaluation only: labels are read after scoring and nothing here feeds a feature, a rule or
a model. Pure Python, so it is usable without numpy or scikit-learn.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from decimal import Decimal
from fractions import Fraction
from typing import Any


def ratio(numerator: int, denominator: int) -> float | None:
    """``numerator / denominator``, or ``None`` when the denominator is zero."""
    return numerator / denominator if denominator else None


def exact_fraction(value: float) -> Fraction:
    """The decimal a fraction was written as: ``0.07`` becomes exactly 7/100.

    Uses the shortest decimal that round-trips to the float, which is the literal a person
    typed in code, an environment variable or a command line.
    """
    return Fraction(str(float(value)))


def share_of(count: int, fraction: float | Fraction, *, round_up: bool = False) -> int:
    """How many whole items ``fraction`` of ``count`` is, free of float rounding error.

    Rounds down by default (never exceed the share); ``round_up`` gives the smallest whole
    number that covers it.
    """
    exact = fraction if isinstance(fraction, Fraction) else exact_fraction(fraction)
    return math.ceil(count * exact) if round_up else math.floor(count * exact)


def _money(value: float) -> Decimal:
    """An amount as the decimal it was written as, so sums carry no float drift."""
    if not math.isfinite(value) or value < 0:
        raise ValueError("amounts must be finite and non-negative")
    return Decimal(repr(float(value)))


def _value_ratio(numerator: Decimal, denominator: Decimal) -> float | None:
    return float(numerator / denominator) if denominator else None


def value_report(outcomes: Iterable[tuple[int, int, float]]) -> dict[str, Any]:
    """Money at stake for ``(is_fraud, is_flagged, amount)`` triples.

    A policy that catches many small frauds and misses one large one can show good recall
    while letting most of the stolen value through, and the reverse. This reports the
    value side: how much fraud value was flagged (``value_recall``) and how much
    legitimate value was held up for review or blocked (``legitimate_value_flag_rate``,
    the customer-friction cost), each with the totals and payment counts behind it.

    Sums are exact decimal arithmetic on the amounts as written, so the result does not
    depend on row order. ``value_recall`` is ``None`` when there is no fraud value
    (including no fraud at all) and ``legitimate_value_flag_rate`` when there is no
    legitimate value; neither is ever reported as ``0.0`` for an empty denominator.
    Amounts are in the dataset's own currency units.
    """
    fraud = fraud_flagged = legit = legit_flagged = Decimal(0)
    fraud_n = fraud_flagged_n = legit_n = legit_flagged_n = 0
    for label, flagged, amount in outcomes:
        money = _money(amount)
        if label:
            fraud += money
            fraud_n += 1
            if flagged:
                fraud_flagged += money
                fraud_flagged_n += 1
        else:
            legit += money
            legit_n += 1
            if flagged:
                legit_flagged += money
                legit_flagged_n += 1
    return {
        "fraud_count": fraud_n,
        "fraud_flagged_count": fraud_flagged_n,
        "fraud_value": float(fraud),
        "fraud_value_flagged": float(fraud_flagged),
        "fraud_value_missed": float(fraud - fraud_flagged),
        "value_recall": _value_ratio(fraud_flagged, fraud),
        "legitimate_count": legit_n,
        "legitimate_flagged_count": legit_flagged_n,
        "legitimate_value": float(legit),
        "legitimate_value_flagged": float(legit_flagged),
        "legitimate_value_flag_rate": _value_ratio(legit_flagged, legit),
    }


def outcome_report(outcomes: Iterable[tuple[int, int]]) -> dict[str, Any]:
    """Counts and rates for ``(is_fraud, is_flagged)`` pairs.

    Precision is ``None`` when nothing was flagged, recall when there was no fraud, and
    prevalence and review rate when there were no transactions at all.
    """
    tp = fp = fn = tn = 0
    for label, flagged in outcomes:
        if label and flagged:
            tp += 1
        elif flagged:
            fp += 1
        elif label:
            fn += 1
        else:
            tn += 1
    total = tp + fp + fn + tn
    return {
        "transactions": total,
        "fraud_prevalence": ratio(tp + fn, total),
        "flagged_count": tp + fp,
        "review_rate": ratio(tp + fp, total),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "confusion": {
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "true_negative": tn,
        },
    }
