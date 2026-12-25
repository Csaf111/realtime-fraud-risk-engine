"""95% Wilson score intervals beside every rate in the shared evaluation contract."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from scipy.stats import binomtest

from fraud_engine.evaluation import INTERVAL_DECIMALS, Z_95, outcome_report, wilson_interval

GOLDEN_PATH = Path(__file__).parent / "fixtures" / "paysim_preauth_fixture.report.json"


def test_z_is_the_two_sided_95_percent_normal_quantile():
    from scipy.stats import norm

    assert pytest.approx(norm.ppf(0.975), abs=1e-15) == Z_95


@pytest.mark.parametrize(
    ("successes", "trials"),
    [(0, 1), (1, 1), (3, 4), (2, 3), (0, 26), (6, 26), (18, 1600), (51, 1600), (17, 18)],
)
def test_matches_scipy_wilson_interval(successes, trials):
    ci = binomtest(successes, trials).proportion_ci(confidence_level=0.95, method="wilson")
    lower, upper = wilson_interval(successes, trials)
    tolerance = 10**-INTERVAL_DECIMALS
    assert lower == pytest.approx(ci.low, abs=tolerance)
    assert upper == pytest.approx(ci.high, abs=tolerance)


def test_interval_brackets_the_point_estimate_and_stays_in_unit_range():
    for trials in (1, 2, 5, 40, 1000):
        for successes in range(trials + 1):
            lower, upper = wilson_interval(successes, trials)
            assert 0.0 <= lower <= successes / trials <= upper <= 1.0


def test_edges_are_exact_not_rounded_off_by_float_error():
    # The Wald interval collapses to [1, 1] at 3/3; Wilson keeps an honest width.
    lower, upper = wilson_interval(3, 3)
    assert upper == 1.0
    assert lower == pytest.approx(0.438503, abs=1e-6)
    assert wilson_interval(0, 3)[0] == 0.0


def test_interval_narrows_as_the_sample_grows():
    widths = [math.fsum((-lo, hi)) for lo, hi in (wilson_interval(n // 4, n) for n in (4, 40, 400))]
    assert widths == sorted(widths, reverse=True)


def test_empty_denominator_has_no_interval_rather_than_zero_width():
    assert wilson_interval(0, 0) is None


@pytest.mark.parametrize(("successes", "trials"), [(-1, 3), (4, 3), (0, -1)])
def test_impossible_counts_are_rejected(successes, trials):
    with pytest.raises(ValueError, match="successes"):
        wilson_interval(successes, trials)


@pytest.mark.parametrize("z", [0.0, -1.0, math.inf, math.nan])
def test_bad_z_is_rejected(z):
    with pytest.raises(ValueError, match="z must"):
        wilson_interval(1, 2, z=z)


def test_outcome_report_gives_an_interval_for_each_rate_from_its_own_counts():
    r = outcome_report([(1, 1), (1, 1), (0, 1), (1, 0), (0, 0), (0, 0), (0, 0), (0, 0)])
    ci = r["confidence_95"]
    assert ci["method"] == "wilson"
    assert ci["precision"] == list(wilson_interval(2, 3))
    assert ci["recall"] == list(wilson_interval(2, 3))
    assert ci["review_rate"] == list(wilson_interval(3, 8))
    assert ci["fraud_prevalence"] == list(wilson_interval(3, 8))


@pytest.mark.parametrize(
    "outcomes",
    [[(1, 0), (0, 0)], [(0, 1), (0, 0)], [(0, 0)], []],
)
def test_interval_is_null_exactly_when_its_rate_is(outcomes):
    r = outcome_report(outcomes)
    for rate in ("fraud_prevalence", "review_rate", "precision", "recall"):
        assert (r["confidence_95"][rate] is None) == (r[rate] is None), rate
    json.dumps(r, allow_nan=False)  # still strict JSON


def test_golden_replay_report_carries_intervals_for_policy_baseline_and_each_type():
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    reports = [
        golden,
        golden["baseline_comparison"]["baseline"],
        *golden["by_transaction_type"].values(),
    ]
    for report in reports:
        c = report["confusion"]
        ci = report["confidence_95"]
        flagged = c["true_positive"] + c["false_positive"]
        assert ci["precision"] == (
            list(wilson_interval(c["true_positive"], flagged)) if flagged else None
        )
