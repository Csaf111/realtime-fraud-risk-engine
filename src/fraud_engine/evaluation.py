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
* A rate from a small denominator comes with its uncertainty: ``outcome_report`` gives a
  95% Wilson score interval beside prevalence, review rate, precision and recall, so
  "precision 0.75 (3/4)" also says it is consistent with anything from about 0.30 to 0.95.

Evaluation only: labels are read after scoring and nothing here feeds a feature, a rule or
a model. Pure Python, so it is usable without numpy or scikit-learn.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Collection, Iterable, Sequence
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
    return _value_from_sums(
        fraud_n,
        fraud_flagged_n,
        fraud,
        fraud_flagged,
        legit_n,
        legit_flagged_n,
        legit,
        legit_flagged,
    )


def _value_from_sums(
    fraud_n: int,
    fraud_flagged_n: int,
    fraud: Decimal,
    fraud_flagged: Decimal,
    legit_n: int,
    legit_flagged_n: int,
    legit: Decimal,
    legit_flagged: Decimal,
) -> dict[str, Any]:
    """The :func:`value_report` fields from already-summed counts and exact amounts."""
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


# Two-sided 95% standard-normal quantile, Φ⁻¹(0.975), to double precision.
Z_95 = 1.959963984540054
# Interval bounds are reported to this many decimals: far finer than any sample this
# project evaluates can resolve, and stable to read in a committed golden report.
INTERVAL_DECIMALS = 6


def wilson_interval(successes: int, trials: int, *, z: float = Z_95) -> tuple[float, float] | None:
    """Wilson score interval for a binomial proportion ``successes / trials``.

    Chosen over the textbook normal ("Wald") interval because fraud metrics live at the
    edges: precision on a handful of alerts, recall on a few dozen frauds, review rates
    near zero. There the Wald interval collapses to zero width at 0/n or n/n and can
    leave ``[0, 1]``; Wilson stays inside it and keeps a sensible width, so 3/3 reads as
    "somewhere between 0.44 and 1", not "exactly 1".

    Returns ``None`` when ``trials`` is zero (the rate itself is undefined), never a
    made-up ``(0, 0)``. Bounds are exact at the edges: 0 successes gives a lower bound of
    0.0 and ``trials`` successes an upper bound of 1.0.
    """
    if trials < 0 or not 0 <= successes <= trials:
        raise ValueError("need 0 <= successes <= trials")
    if not math.isfinite(z) or z <= 0:
        raise ValueError("z must be a positive finite number")
    if trials == 0:
        return None
    p = successes / trials
    z2 = z * z
    denominator = 1 + z2 / trials
    centre = (p + z2 / (2 * trials)) / denominator
    half_width = (z / denominator) * math.sqrt(p * (1 - p) / trials + z2 / (4 * trials * trials))
    lower = 0.0 if successes == 0 else max(0.0, centre - half_width)
    upper = 1.0 if successes == trials else min(1.0, centre + half_width)
    return round(lower, INTERVAL_DECIMALS), round(upper, INTERVAL_DECIMALS)


def _interval(successes: int, trials: int) -> list[float] | None:
    bounds = wilson_interval(successes, trials)
    return None if bounds is None else list(bounds)


#: Decisions in escalating order; a tier report always lists all three.
DECISION_TIERS = ("APPROVE", "REVIEW", "BLOCK")


def decision_tier_report(outcomes: Iterable[tuple[int, str, float]]) -> dict[str, Any]:
    """What happened inside each decision tier for ``(is_fraud, decision, amount)`` triples.

    ``outcome_report`` treats ``REVIEW`` and ``BLOCK`` alike as "flagged", which hides the
    split that matters most to a fraud team: a ``BLOCK`` declines the customer outright,
    while a ``REVIEW`` only queues the payment for an analyst. This reports each tier on
    its own:

    * ``payments`` and ``share`` (of all payments): how often the tier is used. The
      ``BLOCK`` share is the hard-decline rate; the ``REVIEW`` share is analyst workload.
    * ``fraud_count``, ``legitimate_count`` and ``fraud_rate`` (fraud share of the
      tier's payments). For ``BLOCK`` and ``REVIEW`` that is the tier's precision; for
      ``APPROVE`` it is the share of approvals that were fraud (the false omission rate).
    * ``fraud_value`` and ``legitimate_value``: the money that went through the tier,
      exact decimal sums as in :func:`value_report`.

    Every tier is present even when unused, so a report always has the same shape: an
    empty tier has ``payments`` 0 and ``fraud_rate`` ``None``, and ``share`` is ``None``
    only when there are no payments at all. ``confidence_95`` gives Wilson intervals for
    ``share`` and ``fraud_rate``, ``None`` exactly when the rate is.
    """
    counts = {tier: [0, 0] for tier in DECISION_TIERS}  # [fraud, legitimate]
    values = {tier: [Decimal(0), Decimal(0)] for tier in DECISION_TIERS}
    for label, decision, amount in outcomes:
        tier = str(decision).upper()
        if tier not in counts:
            raise ValueError(f"unknown decision {decision!r}; expected one of {DECISION_TIERS}")
        side = 0 if label else 1
        counts[tier][side] += 1
        values[tier][side] += _money(amount)
    total = sum(fraud + legit for fraud, legit in counts.values())
    report: dict[str, Any] = {}
    for tier in DECISION_TIERS:
        fraud, legit = counts[tier]
        payments = fraud + legit
        report[tier] = {
            "payments": payments,
            "share": ratio(payments, total),
            "fraud_count": fraud,
            "legitimate_count": legit,
            "fraud_rate": ratio(fraud, payments),
            "fraud_value": float(values[tier][0]),
            "legitimate_value": float(values[tier][1]),
            "confidence_95": {
                "method": "wilson",
                "share": _interval(payments, total),
                "fraud_rate": _interval(fraud, payments),
            },
        }
    return report


def rule_attribution_report(
    outcomes: Iterable[tuple[int, str, float, Collection[str]]],
    rule_codes: Sequence[str],
) -> dict[str, Any]:
    """Per-rule effectiveness for ``(is_fraud, decision, amount, fired_rule_codes)`` rows.

    The question a fraud-operations team asks of every rule: how often does it fire, how
    much of what it fires on is fraud, how much of all the fraud (by count and by value)
    does it touch, and does it fire mostly on payments the policy approves anyway? Keyed by
    rule code in ``rule_codes`` order (the served rulebook), each entry has:

    * ``fired`` and ``fire_rate``: payments the rule fired on, and their share of all
      payments.
    * ``fraud_count``, ``legitimate_count`` and ``fraud_rate``: the fraud share of the
      payments it fired on (the rule's hit precision).
    * ``fraud_coverage``: the share of *all* fraud payments the rule fired on, ``None``
      when there was no fraud. ``fraud_value_coverage`` is the same by amount.
    * ``fraud_value`` and ``legitimate_value``: summed amounts of the payments it fired on,
      exact decimal sums as in :func:`value_report`.
    * ``by_decision``: how many of its firings ended in each of APPROVE, REVIEW and BLOCK.
      A rule that fires mostly on approved payments adds points without changing outcomes.

    Rules add points, so firing is association, not cause: a rule present on a blocked
    payment did not necessarily decide it. Every rule in ``rule_codes`` is present even
    if it never fired (``fired`` 0, ``fraud_rate`` ``None``); a code in a row that is not
    in ``rule_codes``, or a duplicate code within one row, raises ``ValueError``.
    ``confidence_95`` gives Wilson intervals for ``fire_rate``, ``fraud_rate`` and
    ``fraud_coverage``, ``None`` exactly when the rate is.
    """
    order = list(rule_codes)
    if len(set(order)) != len(order):
        raise ValueError("rule_codes must be unique")
    fired = {code: [0, 0] for code in order}  # [fraud, legitimate]
    values = {code: [Decimal(0), Decimal(0)] for code in order}
    tiers = {code: dict.fromkeys(DECISION_TIERS, 0) for code in order}
    total = total_fraud = 0
    total_fraud_value = Decimal(0)
    for label, decision, amount, codes in outcomes:
        tier = str(decision).upper()
        if tier not in DECISION_TIERS:
            raise ValueError(f"unknown decision {decision!r}; expected one of {DECISION_TIERS}")
        money = _money(amount)
        hits = list(codes)
        if len(set(hits)) != len(hits):
            raise ValueError(f"duplicate rule code in one payment: {sorted(hits)}")
        unknown = set(hits) - fired.keys()
        if unknown:
            raise ValueError(f"rule code(s) not in the rulebook: {sorted(unknown)}")
        total += 1
        if label:
            total_fraud += 1
            total_fraud_value += money
        side = 0 if label else 1
        for code in hits:
            fired[code][side] += 1
            values[code][side] += money
            tiers[code][tier] += 1
    report: dict[str, Any] = {}
    for code in order:
        fraud, legit = fired[code]
        count = fraud + legit
        report[code] = {
            "fired": count,
            "fire_rate": ratio(count, total),
            "fraud_count": fraud,
            "legitimate_count": legit,
            "fraud_rate": ratio(fraud, count),
            "fraud_coverage": ratio(fraud, total_fraud),
            "fraud_value": float(values[code][0]),
            "legitimate_value": float(values[code][1]),
            "fraud_value_coverage": _value_ratio(values[code][0], total_fraud_value),
            "by_decision": tiers[code],
            "confidence_95": {
                "method": "wilson",
                "fire_rate": _interval(count, total),
                "fraud_rate": _interval(fraud, count),
                "fraud_coverage": _interval(fraud, total_fraud),
            },
        }
    return report


def outcome_report(outcomes: Iterable[tuple[int, int]]) -> dict[str, Any]:
    """Counts and rates for ``(is_fraud, is_flagged)`` pairs.

    Precision is ``None`` when nothing was flagged, recall when there was no fraud, and
    prevalence and review rate when there were no transactions at all.

    ``confidence_95`` gives a 95% Wilson score interval ``[lower, upper]`` for each of
    those rates, ``None`` exactly when the rate is. Each treats its denominator as fixed
    (precision given the alerts raised, recall given the frauds present) and the rows as
    independent draws, which payments from one account are not: read the intervals as
    "how much could this move on another sample of the same size", a floor on the
    uncertainty rather than a guarantee.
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
    return _outcome_from_counts(tp, fp, fn, tn)


def _outcome_from_counts(tp: int, fp: int, fn: int, tn: int) -> dict[str, Any]:
    """The :func:`outcome_report` fields from confusion-matrix counts."""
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
        "confidence_95": {
            "method": "wilson",
            "fraud_prevalence": _interval(tp + fn, total),
            "review_rate": _interval(tp + fp, total),
            "precision": _interval(tp, tp + fp),
            "recall": _interval(tp, tp + fn),
        },
    }


#: Default replay slice width: one simulated day (a PaySim ``step`` is one hour).
DEFAULT_SLICE_STEPS = 24


def _spread(slices: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    """Lowest and highest defined ``metric`` across ``slices``, with where they occurred."""
    defined = [s for s in slices if s[metric] is not None]
    if not defined:
        return {
            "slices_defined": 0,
            "min": None,
            "min_first_step": None,
            "max": None,
            "max_first_step": None,
            "range": None,
        }
    low = min(defined, key=lambda s: (s[metric], s["first_step"]))
    high = max(defined, key=lambda s: (s[metric], -s["first_step"]))
    return {
        "slices_defined": len(defined),
        "min": low[metric],
        "min_first_step": low["first_step"],
        "max": high[metric],
        "max_first_step": high["first_step"],
        "range": high[metric] - low[metric],
    }


def time_slice_report(
    outcomes: Iterable[tuple[int, int, int, float]],
    slice_steps: int = DEFAULT_SLICE_STEPS,
) -> dict[str, Any]:
    """Outcomes per consecutive window of ``slice_steps`` steps for ``(step, is_fraud,
    is_flagged, amount)`` rows, so a reader can see whether a headline rate holds over time.

    A single precision or recall over a whole replay can hide a policy that works in one
    week and fails in the next (a fraud pattern that appears mid-sample, a velocity rule
    that only fires once state has warmed up). This splits the run into windows of
    ``slice_steps`` steps, aligned to the first step in the data (window ``k`` covers steps
    ``first + k * slice_steps`` to ``first + (k + 1) * slice_steps - 1``), and reports each
    with the same contract as the overall report: :func:`outcome_report` counts, rates and
    Wilson intervals, plus :func:`value_report` money outcomes.

    Every window from the first to the last observed step is listed, including empty ones
    (``transactions`` 0, every rate ``None``), so a gap in the data is visible rather than
    silently skipped. ``stability`` gives the lowest and highest defined precision, recall
    and review rate across windows, where they occurred and how many windows defined them;
    a window with no fraud has no recall and is left out of the recall spread, not counted
    as 0. Small windows have wide intervals: compare windows through their
    ``confidence_95``, not their point estimates alone.

    ``step`` is used only to group already-scored rows for evaluation; it never reaches a
    feature, rule or model through this function.
    """
    if isinstance(slice_steps, bool) or not isinstance(slice_steps, int) or slice_steps < 1:
        raise ValueError("slice_steps must be a positive integer")
    rows = list(outcomes)
    if any(isinstance(step, bool) or not isinstance(step, int) or step < 0 for step, *_ in rows):
        raise ValueError("step must be a nonnegative integer")
    if any(later[0] < earlier[0] for earlier, later in itertools.pairwise(rows)):
        raise ValueError("rows must be ordered by non-decreasing step")
    slices: list[dict[str, Any]] = []
    if rows:
        first = rows[0][0]
        windows = (rows[-1][0] - first) // slice_steps + 1
        grouped: list[list[tuple[int, int, float]]] = [[] for _ in range(windows)]
        for step, label, flagged, amount in rows:
            grouped[(step - first) // slice_steps].append((label, flagged, amount))
        for index, members in enumerate(grouped):
            start = first + index * slice_steps
            slices.append(
                {
                    "first_step": start,
                    "last_step": start + slice_steps - 1,
                    **outcome_report((label, flagged) for label, flagged, _ in members),
                    "value": value_report(members),
                }
            )
    return {
        "slice_steps": slice_steps,
        "alignment": "windows start at the first replayed step",
        "slices": slices,
        "stability": {
            "slices": len(slices),
            "empty_slices": sum(1 for s in slices if s["transactions"] == 0),
            "slices_without_fraud": sum(
                1 for s in slices if s["transactions"] and s["fraud_prevalence"] == 0
            ),
            "precision": _spread(slices, "precision"),
            "recall": _spread(slices, "recall"),
            "review_rate": _spread(slices, "review_rate"),
        },
    }


def _check_score(score: object) -> float:
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
        raise ValueError("scores must be finite numbers")
    return float(score)


def operating_point_report(outcomes: Iterable[tuple[int, float, int, float]]) -> dict[str, Any]:
    """What every score cut-off would have done, for ``(is_fraud, score, is_flagged, amount)``.

    The served policy is one point on a curve: it flags a payment when its score reaches
    the configured review threshold. A fraud team sizing an analyst queue asks the rest of
    the curve: "if we raised the threshold, how much of the review load would go, and how
    much fraud (by count and by value) would we stop catching?" This answers it from the
    scores the policy already returned, without re-scoring anything.

    There is one point per distinct observed score, highest first. Point ``t`` flags every
    payment with ``score >= t`` (ties are never split: a threshold cannot separate payments
    with the same score) and reports it with the same contract as the overall report:
    :func:`outcome_report` counts, rates and Wilson intervals plus :func:`value_report`
    money outcomes. ``payments_at_threshold`` counts the payments scoring exactly ``t``.
    Because each point flags a strict superset of the one before, at most one point flags
    exactly the payments the served policy flagged; it is marked ``served_policy`` and its
    threshold is ``served_policy_threshold`` (``None`` when no cut-off reproduces the served
    decisions, for example when the policy flagged nothing).

    The points are counted in one pass over the rows sorted by score, so the cost grows
    with the rows, not rows times thresholds. A score with many distinct values (a model
    probability) gives one point per value; the v2 rule score is a sum of a few fixed
    rule points, so it has few. Scores are heuristic queue priorities, not probabilities:
    a cut-off's precision is what it was on these rows, not a calibrated fraud rate.

    Evaluation only: labels are read after scoring and nothing here feeds a feature, a rule
    or a model.
    """
    rows = [
        (int(label), _check_score(score), bool(flagged), _money(amount))
        for label, score, flagged, amount in outcomes
    ]
    if any(label not in (0, 1) for label, *_ in rows):
        raise ValueError("labels must be binary")
    total_fraud = sum(label for label, *_ in rows)
    total_legit = len(rows) - total_fraud
    fraud_value = sum((m for label, _, _, m in rows if label), Decimal(0))
    legit_value = sum((m for label, _, _, m in rows if not label), Decimal(0))
    served_count = sum(1 for *_, flagged, _ in rows if flagged)
    ordered = sorted(rows, key=lambda row: -row[1])
    tp = fp = 0
    tp_value = fp_value = Decimal(0)
    served_inside = 0  # served-flagged payments at or above the current cut-off
    points: list[dict[str, Any]] = []
    served_threshold: float | None = None
    pos = 0
    while pos < len(ordered):
        threshold = ordered[pos][1]
        end = pos
        while end < len(ordered) and ordered[end][1] == threshold:
            label, _, flagged, money = ordered[end]
            if label:
                tp += 1
                tp_value += money
            else:
                fp += 1
                fp_value += money
            served_inside += flagged
            end += 1
        # Nested sets: the cut-off reproduces the served decisions exactly when it flags
        # as many payments as the policy did and all of the policy's alerts are inside it.
        served = served_count > 0 and tp + fp == served_count == served_inside
        if served:
            served_threshold = threshold
        points.append(
            {
                "threshold": threshold,
                "payments_at_threshold": end - pos,
                **_outcome_from_counts(tp, fp, total_fraud - tp, total_legit - fp),
                "value": _value_from_sums(
                    total_fraud,
                    tp,
                    fraud_value,
                    tp_value,
                    total_legit,
                    fp,
                    legit_value,
                    fp_value,
                ),
                "served_policy": served,
            }
        )
        pos = end
    return {
        "rule": "flag when risk_score >= threshold",
        "thresholds": len(points),
        "served_policy_threshold": served_threshold,
        "points": points,
        "note": (
            "One point per distinct observed score, highest first; counts at each point are "
            "cumulative. Scores are heuristic queue priorities, not calibrated probabilities."
        ),
    }
