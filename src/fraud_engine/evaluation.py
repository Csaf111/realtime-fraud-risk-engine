"""Shared reporting for a flag / don't-flag policy against known fraud labels.

Every offline evaluator (training, threshold selection, alert budgets, the temporal
holdout, the promotion gate and the PaySim replay) follows the same two rules, defined
here once:

* A rate is never reported without the counts behind it, so a reader can see that a
  precision of 1.0 came from 2 alerts rather than 2,000.
* A rate whose denominator is zero is undefined and reported as ``None`` (JSON ``null``),
  never ``0.0``: "nothing was flagged" and "everything flagged was wrong" are different
  findings, and only the second is a precision of zero.

Evaluation only: labels are read after scoring and nothing here feeds a feature, a rule or
a model. Pure Python, so it is usable without numpy or scikit-learn.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any


def ratio(numerator: int, denominator: int) -> float | None:
    """``numerator / denominator``, or ``None`` when the denominator is zero."""
    return numerator / denominator if denominator else None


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
