"""Value-weighted outcomes: fraud value flagged and legitimate value held up."""

from __future__ import annotations

import csv
import json
import math
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from scripts.replay_paysim_preauth import FIXTURE_PATH

from fraud_engine.baseline import AmountBaseline, compare_with_baseline
from fraud_engine.evaluation import value_report

GOLDEN_PATH = FIXTURE_PATH.with_name("paysim_preauth_fixture.report.json")


def test_value_report_counts_and_sums_every_cell():
    r = value_report([(1, 1, 900.0), (1, 0, 100.0), (0, 1, 50.0), (0, 0, 950.0)])
    assert r == {
        "fraud_count": 2,
        "fraud_flagged_count": 1,
        "fraud_value": 1000.0,
        "fraud_value_flagged": 900.0,
        "fraud_value_missed": 100.0,
        "value_recall": 0.9,
        "legitimate_count": 2,
        "legitimate_flagged_count": 1,
        "legitimate_value": 1000.0,
        "legitimate_value_flagged": 50.0,
        "legitimate_value_flag_rate": 0.05,
    }


def test_value_recall_differs_from_count_recall():
    """Catching the one large fraud is most of the money even at a count recall of 1/3."""
    r = value_report([(1, 1, 10_000.0), (1, 0, 5.0), (1, 0, 5.0)])
    assert r["fraud_flagged_count"] / r["fraud_count"] == pytest.approx(1 / 3)
    assert r["value_recall"] == pytest.approx(10_000 / 10_010)


def test_empty_and_one_sided_samples_are_undefined_not_zero():
    empty = value_report([])
    assert empty["value_recall"] is None
    assert empty["legitimate_value_flag_rate"] is None
    assert empty["fraud_value"] == 0.0 and empty["fraud_count"] == 0

    no_fraud = value_report([(0, 1, 20.0), (0, 0, 80.0)])
    assert no_fraud["value_recall"] is None
    assert no_fraud["legitimate_value_flag_rate"] == 0.2

    only_fraud = value_report([(1, 0, 70.0)])
    assert only_fraud["value_recall"] == 0.0  # fraud existed and none was flagged
    assert only_fraud["legitimate_value_flag_rate"] is None


def test_zero_value_fraud_leaves_value_recall_undefined_but_keeps_the_count():
    r = value_report([(1, 1, 0.0)])
    assert r["fraud_count"] == 1 and r["fraud_flagged_count"] == 1
    assert r["value_recall"] is None


def test_sums_are_exact_decimals_and_order_independent():
    rows = [(1, 1, 0.1), (1, 1, 0.2), (1, 0, 0.3)]
    forward, backward = value_report(rows), value_report(list(reversed(rows)))
    assert forward == backward
    assert forward["fraud_value_flagged"] == 0.3  # float 0.1 + 0.2 would be 0.30000000000000004
    assert forward["fraud_value"] == 0.6
    assert forward["value_recall"] == 0.5


@pytest.mark.parametrize("amount", [-1.0, math.nan, math.inf])
def test_invalid_amounts_are_rejected(amount):
    with pytest.raises(ValueError, match="finite and non-negative"):
        value_report([(1, 1, amount)])


def test_baseline_comparison_reports_the_baseline_value_side():
    comparison = compare_with_baseline(
        labels=[1, 0, 1],
        policy_flags=[True, False, False],
        policy_scores=[0.9, 0.1, 0.2],
        amounts=[300_000.0, 250_000.0, 40.0],
        baseline=AmountBaseline(200_000.0),
    )
    value = comparison["baseline"]["value"]
    assert value["fraud_value_flagged"] == 300_000.0
    assert value["fraud_value_missed"] == 40.0
    assert value["legitimate_value_flagged"] == 250_000.0
    assert value["legitimate_value_flag_rate"] == 1.0


def _fixture_rows() -> list[dict[str, str]]:
    with FIXTURE_PATH.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_golden_value_totals_match_the_fixture_csv():
    """The report's totals are recomputed here straight from the committed CSV."""
    golden: dict[str, Any] = json.loads(Path(GOLDEN_PATH).read_text(encoding="utf-8"))
    rows = _fixture_rows()
    fraud = sum((Decimal(r["amount"]) for r in rows if r["isFraud"] == "1"), Decimal(0))
    legit = sum((Decimal(r["amount"]) for r in rows if r["isFraud"] == "0"), Decimal(0))
    for value in (golden["value"], golden["baseline_comparison"]["baseline"]["value"]):
        assert value["fraud_value"] == float(fraud)
        assert value["legitimate_value"] == float(legit)
        assert value["fraud_value_flagged"] + value["fraud_value_missed"] == float(fraud)

    baseline_flagged_legit = sum(
        (
            Decimal(r["amount"])
            for r in rows
            if r["isFraud"] == "0" and Decimal(r["amount"]) >= Decimal(200_000)
        ),
        Decimal(0),
    )
    baseline_value = golden["baseline_comparison"]["baseline"]["value"]
    assert baseline_value["legitimate_value_flagged"] == float(baseline_flagged_legit)

    by_type = golden["by_transaction_type"]
    assert sum(v["value"]["fraud_value"] for v in by_type.values()) == float(fraud)
    for txn_type, v in by_type.items():
        assert (
            v["value"]["fraud_count"]
            == v["confusion"]["true_positive"] + v["confusion"]["false_negative"]
        ), txn_type
        assert v["value"]["fraud_flagged_count"] == v["confusion"]["true_positive"], txn_type
