"""Operating points (``operating_points``): what every score cut-off would have done."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import pytest
from scripts.replay_paysim_preauth import FIXTURE_PATH

from fraud_engine.evaluation import operating_point_report, outcome_report, value_report

GOLDEN_PATH = FIXTURE_PATH.with_name("paysim_preauth_fixture.report.json")

# (is_fraud, score, served_flag, amount); the served policy flags score >= 0.5.
ROWS = [
    (1, 0.9, 1, 1000.0),
    (0, 0.9, 1, 10.0),
    (1, 0.5, 1, 250.5),
    (0, 0.3, 0, 40.0),
    (1, 0.3, 0, 5.25),
    (0, 0.0, 0, 7.0),
]


def test_each_point_matches_the_overall_contract_at_that_cut_off() -> None:
    report = operating_point_report(ROWS)
    assert [p["threshold"] for p in report["points"]] == [0.9, 0.5, 0.3, 0.0]
    assert report["thresholds"] == 4
    for point in report["points"]:
        t = point["threshold"]
        flagged = [(label, int(score >= t), amount) for label, score, _, amount in ROWS]
        expected = outcome_report((label, flag) for label, flag, _ in flagged)
        assert {k: point[k] for k in expected} == expected
        assert point["value"] == value_report(flagged)


def test_ties_are_never_split_and_are_counted_at_their_threshold() -> None:
    points = operating_point_report(ROWS)["points"]
    assert [p["payments_at_threshold"] for p in points] == [2, 1, 2, 1]
    # Both 0.9 payments enter together: no cut-off flags one of them without the other.
    assert [p["flagged_count"] for p in points] == [2, 3, 5, 6]
    last = points[-1]
    assert last["review_rate"] == 1.0
    assert last["confusion"]["true_negative"] == last["confusion"]["false_negative"] == 0


def test_the_cut_off_that_reproduces_the_served_decisions_is_marked() -> None:
    report = operating_point_report(ROWS)
    assert report["served_policy_threshold"] == 0.5
    assert [p["served_policy"] for p in report["points"]] == [False, True, False, False]


def test_no_point_is_marked_when_no_cut_off_reproduces_the_served_decisions() -> None:
    nothing_flagged = [(label, score, 0, amount) for label, score, _, amount in ROWS]
    assert operating_point_report(nothing_flagged)["served_policy_threshold"] is None
    # Same count as the 0.5 cut-off, but one alert sits below it: not a score cut-off.
    not_a_cut_off = [(1, 0.9, 1, 1.0), (0, 0.9, 1, 1.0), (1, 0.5, 0, 1.0), (0, 0.3, 1, 1.0)]
    report = operating_point_report(not_a_cut_off)
    assert report["served_policy_threshold"] is None
    assert not any(p["served_policy"] for p in report["points"])


def test_row_order_does_not_change_the_report() -> None:
    shuffled = list(ROWS)
    random.Random(7).shuffle(shuffled)
    assert operating_point_report(shuffled) == operating_point_report(ROWS)


def test_empty_input_has_no_points_and_no_served_threshold() -> None:
    report = operating_point_report([])
    assert report["thresholds"] == 0
    assert report["points"] == []
    assert report["served_policy_threshold"] is None


def test_undefined_rates_stay_null_at_every_point() -> None:
    legit_only = [(0, 0.6, 1, 5.0), (0, 0.2, 0, 5.0)]
    for point in operating_point_report(legit_only)["points"]:
        assert point["recall"] is None
        assert point["confidence_95"]["recall"] is None
        assert point["value"]["value_recall"] is None


@pytest.mark.parametrize("score", [None, math.nan, math.inf, True, "0.5"])
def test_non_finite_or_non_numeric_scores_are_refused(score: object) -> None:
    with pytest.raises(ValueError, match="finite numbers"):
        operating_point_report([(1, score, 1, 1.0)])  # type: ignore[list-item]


def test_non_binary_labels_are_refused() -> None:
    with pytest.raises(ValueError, match="binary"):
        operating_point_report([(2, 0.5, 1, 1.0)])


def test_fixture_served_point_is_the_headline_result_and_block_point_the_block_tier() -> None:
    golden = json.loads(Path(GOLDEN_PATH).read_text(encoding="utf-8"))
    section = golden["operating_points"]
    served = [p for p in section["points"] if p["served_policy"]]
    assert len(served) == 1
    point = served[0]
    assert point["threshold"] == section["served_policy_threshold"] == 0.5
    for key in ("flagged_count", "review_rate", "precision", "recall", "confusion"):
        assert point[key] == golden[key]
    assert point["value"] == golden["value"]
    # The 0.8 cut-off is the served BLOCK threshold: it flags exactly the BLOCK tier.
    block = next(p for p in section["points"] if p["threshold"] == 0.8)
    assert block["flagged_count"] == golden["by_decision"]["BLOCK"]["payments"]
    assert block["confusion"]["true_positive"] == golden["by_decision"]["BLOCK"]["fraud_count"]
    # The lowest cut-off flags every replayed payment.
    assert section["points"][-1]["flagged_count"] == golden["transactions"]
    thresholds = [p["threshold"] for p in section["points"]]
    assert thresholds == sorted(set(thresholds), reverse=True)
