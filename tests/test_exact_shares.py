"""Shares of a count follow the decimal an operator wrote, not its binary approximation.

Every expected count below differs from what plain float arithmetic gives
(``ceil(100 * 0.07) == 8``, ``floor(100 * 0.29) == 28``, ``int(10 * (0.7 + 0.1)) == 7``).
"""

from __future__ import annotations

import math
from fractions import Fraction

import pandas as pd
import pytest
from scripts.temporal_windows import split_by_step

from fraud_engine.alert_budget import evaluate_alert_budgets
from fraud_engine.evaluation import exact_fraction, share_of
from fraud_engine.holdout_metrics import evaluate_partition
from fraud_engine.preprocessing import temporal_split
from fraud_engine.temporal_holdout import chronological_holdout


def test_float_arithmetic_really_is_off_by_one_here():
    """Guards the premise: if these ever hold, the tests below prove nothing."""
    assert math.ceil(100 * 0.07) == 8
    assert math.floor(100 * 0.29) == 28
    assert int(10 * (0.7 + 0.1)) == 7
    assert int(10 * (1 - 0.3)) == 7 and int(90 * 0.7) == 62


@pytest.mark.parametrize("percent", range(1, 101))
def test_whole_percentages_of_round_counts_are_exact_in_both_directions(percent):
    for hundreds in (1, 2, 3, 7, 63_626):
        n = hundreds * 100
        assert share_of(n, percent / 100) == percent * hundreds
        assert share_of(n, percent / 100, round_up=True) == percent * hundreds


def test_inexact_shares_still_round_the_documented_way():
    assert share_of(101, 0.07) == 7
    assert share_of(101, 0.07, round_up=True) == 8
    assert share_of(2, 0.01) == 0
    assert share_of(2, 0.01, round_up=True) == 1
    assert share_of(0, 0.5) == share_of(0, 0.5, round_up=True) == 0
    assert share_of(10, Fraction(1, 3)) == 3


def test_exact_fraction_handles_exponents_and_rejects_non_finite():
    assert exact_fraction(1e-05) == Fraction(1, 100_000)
    assert exact_fraction(1) == 1
    for bad in (math.nan, math.inf):
        with pytest.raises(ValueError):
            exact_fraction(bad)


def test_holdout_capacity_is_not_overspent_by_rounding():
    report = evaluate_partition([0.5] * 100, [0] * 100, range(100), budgets=(0.07,))
    assert report["alert_budgets"]["0.07"]["alerts"] == 7
    assert report["alert_budgets"]["0.07"]["actual_fraction"] == 0.07


def test_holdout_reports_the_overspend_of_a_tiny_partition():
    report = evaluate_partition([0.9, 0.1, 0.2, 0.3], [1, 0, 0, 0], range(4), budgets=(0.01,))
    assert report["alert_budgets"]["0.01"]["alerts"] == 1
    assert report["alert_budgets"]["0.01"]["actual_fraction"] == 0.25


def test_alert_budget_uses_the_whole_capacity():
    result = evaluate_alert_budgets([0.5] * 100, [0] * 100, [0.29])[0]
    assert (result.alerts, result.actual_fraction) == (29, 0.29)


def test_holdout_split_keeps_the_whole_training_share():
    split = chronological_holdout(
        range(90), train_fraction=0.7, validation_fraction=0.1, embargo_steps=0
    )
    assert (len(split.train), len(split.validation), len(split.test)) == (63, 9, 18)


def test_temporal_windows_keep_the_whole_validation_share():
    windows = split_by_step(
        [{"step": step} for step in range(10)],
        train_fraction=0.7,
        validation_fraction=0.1,
        embargo_steps=0,
    )
    assert (len(windows.train), len(windows.validation), len(windows.test)) == (7, 1, 2)


def test_training_split_keeps_the_whole_training_share():
    frame = pd.DataFrame({"step": range(90)})
    train, test, _ = temporal_split(frame, test_frac=0.3, gap_steps=0)
    assert (len(train), len(test)) == (63, 27)
