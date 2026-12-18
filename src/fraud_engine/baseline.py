"""A deliberately simple decision-time baseline to compare the v2 rules policy with.

"Recall 0.50" means little on its own: would one obvious rule have done as well? The
baseline here flags every payment at or above a fixed amount. It needs only the requested
``amount``, which is known when a payment is initiated, and no balance, velocity or type
logic, so a richer policy should have to justify itself against it.

The threshold is an input fixed before the run, never fitted to labels or to the sample
being evaluated. The two policies flag different numbers of payments, so compare precision
and recall together with the flagged counts, or use average precision, which ranks every
payment (v2 by heuristic score, the baseline by amount) without any threshold.

Evaluation only: labels are read after both policies have decided, and nothing here feeds
a feature, a rule or a live score.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .average_precision import average_precision
from .evaluation import outcome_report, value_report

#: Same value as the default ``FRE_HIGH_AMOUNT_THRESHOLD`` (rule P002) and the simulator's
#: own legacy rule, so it was not chosen by looking at any evaluation result.
DEFAULT_AMOUNT_THRESHOLD = 200_000.0


@dataclass(frozen=True)
class AmountBaseline:
    """Flag a payment when its amount is at or above a fixed threshold."""

    threshold: float = DEFAULT_AMOUNT_THRESHOLD

    def __post_init__(self) -> None:
        if not math.isfinite(self.threshold) or self.threshold <= 0:
            raise ValueError("baseline amount threshold must be finite and positive")

    def flags(self, amount: float) -> bool:
        return amount >= self.threshold

    def describe(self) -> dict[str, Any]:
        return {
            "name": "amount_threshold",
            "rule": "flag when amount >= amount_threshold",
            "amount_threshold": self.threshold,
            "inputs": ["amount"],
            "threshold_selection": "fixed before the run; not fitted to labels or this sample",
        }


def ranking_quality(scores: Sequence[float], labels: Sequence[int]) -> float | None:
    """Average precision over the whole sample; ``None`` without any fraud (or any rows)."""
    if not scores and not labels:
        return None
    return average_precision(scores, labels, range(len(labels)))


def _paired_counts(policy: Sequence[bool], baseline: Sequence[bool]) -> dict[str, int]:
    pairs = list(zip(policy, baseline, strict=True))
    return {
        "transactions": len(pairs),
        "flagged_by_both": pairs.count((True, True)),
        "flagged_by_policy_only": pairs.count((True, False)),
        "flagged_by_baseline_only": pairs.count((False, True)),
        "flagged_by_neither": pairs.count((False, False)),
    }


def compare_with_baseline(
    *,
    labels: Sequence[int],
    policy_flags: Sequence[bool],
    policy_scores: Sequence[float],
    amounts: Sequence[float],
    baseline: AmountBaseline | None = None,
) -> dict[str, Any]:
    """Report the baseline on the same payments, and where the two policies disagree.

    ``agreement`` splits fraud and legitimate payments by which policy flagged them: equal
    recall can hide two policies catching different fraud, and the totals alone cannot
    show it. Undefined rates are ``None``, as everywhere in :mod:`fraud_engine.evaluation`.
    """
    if not len(labels) == len(policy_flags) == len(policy_scores) == len(amounts):
        raise ValueError("labels, flags, scores and amounts must have the same length")
    baseline = baseline or AmountBaseline()
    baseline_flags = [baseline.flags(amount) for amount in amounts]

    def agreement(label: int) -> dict[str, int]:
        rows = [i for i, value in enumerate(labels) if value == label]
        return _paired_counts(
            [bool(policy_flags[i]) for i in rows], [baseline_flags[i] for i in rows]
        )

    return {
        "baseline": {
            **baseline.describe(),
            **outcome_report(
                (label, int(flag)) for label, flag in zip(labels, baseline_flags, strict=True)
            ),
            "value": value_report(
                (label, int(flag), amount)
                for label, flag, amount in zip(labels, baseline_flags, amounts, strict=True)
            ),
        },
        "average_precision": {
            "policy": ranking_quality(policy_scores, labels),
            "baseline": ranking_quality(amounts, labels),
            "fraud_count": sum(labels),
            "ranked_by": {"policy": "risk_score", "baseline": "amount"},
        },
        "agreement": {"fraud": agreement(1), "legitimate": agreement(0)},
        "note": (
            "The policies flag different numbers of payments: read precision and recall with "
            "the flagged counts. Neither ranking score is a fraud probability."
        ),
    }
