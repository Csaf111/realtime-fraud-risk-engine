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
