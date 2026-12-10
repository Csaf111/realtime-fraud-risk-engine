"""Probability calibration report for a held-out window: Brier score and reliability bins.

Ranking metrics (ROC-AUC, PR-AUC) say nothing about whether a model's probabilities can
be read as probabilities. Both training paths fit with class-balanced weights, which
deliberately inflates scores for the rare fraud class, so a model can rank well and
still say "0.7" for transactions that are fraud far less than 70% of the time. This
report makes that visible on the same future, gapped test window as the other metrics.

It is evaluation only: it reads model scores and the test labels after fitting, never
feeds anything back into features or thresholds, and fits no recalibration map.

* ``brier``: mean squared error of the probabilities (lower is better).
* ``brier_reference``: Brier score of always predicting the window's prevalence;
  ``brier_skill = 1 - brier / brier_reference`` (> 0 beats that constant; ``None`` when
  the window holds a single class, where the reference is zero and skill is undefined).
* ``ece`` / ``mce``: expected (count-weighted mean) and maximum absolute gap between the
  mean score and the observed fraud rate over equal-width score bins. Empty bins are
  reported with ``count == 0`` and ``None`` statistics and contribute nothing.
"""

from __future__ import annotations

from collections.abc import Sequence
from math import isfinite
from typing import Any

DEFAULT_BINS = 10


def _validate(scores: Sequence[float], labels: Sequence[int], n_bins: int) -> None:
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer")
    if len(scores) != len(labels):
        raise ValueError("scores and labels length mismatch")
    if not len(scores):
        raise ValueError("calibration needs at least one scored row")
    for s in scores:
        if isinstance(s, (bool, str)) or not isfinite(s) or not 0.0 <= s <= 1.0:
            raise ValueError("scores must be finite probabilities in [0, 1]")
    for y in labels:
        if isinstance(y, bool) or y not in (0, 1):
            raise ValueError("labels must be binary 0/1")


def _bin_index(score: float, n_bins: int) -> int:
    # Equal-width bins [k/n, (k+1)/n); the last bin also closes at 1.0.
    return min(int(score * n_bins), n_bins - 1)


def calibration_report(
    labels: Sequence[int], scores: Sequence[float], n_bins: int = DEFAULT_BINS
) -> dict[str, Any]:
    """Brier score, Brier skill and a reliability table for probabilities on one window."""
    _validate(scores, labels, n_bins)
    ys = [int(y) for y in labels]
    ps = [float(p) for p in scores]
    n = len(ps)
    positives = sum(ys)
    prevalence = positives / n
    brier = sum((p - y) ** 2 for p, y in zip(ps, ys, strict=True)) / n
    reference = prevalence * (1.0 - prevalence)

    counts = [0] * n_bins
    score_sums = [0.0] * n_bins
    label_sums = [0] * n_bins
    for p, y in zip(ps, ys, strict=True):
        k = _bin_index(p, n_bins)
        counts[k] += 1
        score_sums[k] += p
        label_sums[k] += y

    bins: list[dict[str, Any]] = []
    ece = 0.0
    mce = 0.0
    for k in range(n_bins):
        count = counts[k]
        entry: dict[str, Any] = {
            "lower": k / n_bins,
            "upper": (k + 1) / n_bins,
            "count": count,
            "mean_score": None,
            "fraud_rate": None,
        }
        if count:
            mean_score = score_sums[k] / count
            fraud_rate = label_sums[k] / count
            gap = abs(mean_score - fraud_rate)
            ece += count / n * gap
            mce = max(mce, gap)
            entry["mean_score"] = mean_score
            entry["fraud_rate"] = fraud_rate
        bins.append(entry)

    return {
        "n": n,
        "positives": positives,
        "prevalence": prevalence,
        "mean_score": sum(ps) / n,
        "brier": brier,
        "brier_reference": reference,
        "brier_skill": (1.0 - brier / reference) if reference > 0 else None,
        "ece": ece,
        "mce": mce,
        "n_bins": n_bins,
        "bins": bins,
    }


def summary_line(report: dict[str, Any]) -> str:
    """One-line human summary for the training CLI."""
    skill = report["brier_skill"]
    skill_txt = "n/a" if skill is None else f"{skill:.3f}"
    return (
        f"Calibration (test window): Brier={report['brier']:.4f} "
        f"skill={skill_txt} ECE={report['ece']:.4f} "
        f"mean score={report['mean_score']:.4f} vs fraud rate={report['prevalence']:.4f}"
    )
