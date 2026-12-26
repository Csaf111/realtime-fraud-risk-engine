"""Per-decision-tier outcomes: what APPROVE, REVIEW and BLOCK each contain."""

from __future__ import annotations

import csv
import json

import pytest
from scripts.replay_paysim_preauth import FIXTURE_PATH

from fraud_engine.evaluation import (
    DECISION_TIERS,
    decision_tier_report,
    outcome_report,
    value_report,
    wilson_interval,
)

GOLDEN_PATH = FIXTURE_PATH.with_name("paysim_preauth_fixture.report.json")


def test_counts_rates_and_values_per_tier():
    r = decision_tier_report(
        [
            (1, "BLOCK", 500.0),
            (0, "BLOCK", 100.0),
            (1, "REVIEW", 50.0),
            (0, "APPROVE", 10.0),
            (0, "APPROVE", 20.0),
            (1, "approve", 5.0),  # decisions are case-insensitive
        ]
    )
    assert list(r) == list(DECISION_TIERS)
    block = r["BLOCK"]
    assert block["payments"] == 2
    assert block["share"] == pytest.approx(2 / 6)
    assert (block["fraud_count"], block["legitimate_count"]) == (1, 1)
    assert block["fraud_rate"] == 0.5
    assert (block["fraud_value"], block["legitimate_value"]) == (500.0, 100.0)
    approve = r["APPROVE"]
    assert approve["fraud_rate"] == pytest.approx(1 / 3)  # false omission rate
    assert approve["confidence_95"]["fraud_rate"] == list(wilson_interval(1, 3) or ())
    assert r["REVIEW"]["confidence_95"]["share"] == list(wilson_interval(1, 6) or ())


def test_unused_tier_is_present_with_undefined_fraud_rate():
    r = decision_tier_report([(0, "APPROVE", 10.0), (1, "REVIEW", 20.0)])
    block = r["BLOCK"]
    assert block["payments"] == 0
    assert block["share"] == 0.0  # a real rate: no payment was blocked
    assert block["fraud_rate"] is None  # undefined, never 0.0
    assert block["confidence_95"]["fraud_rate"] is None
    assert block["confidence_95"]["share"] == [0.0, 0.65762]


def test_empty_sample_has_every_rate_undefined():
    r = decision_tier_report([])
    for tier in DECISION_TIERS:
        assert r[tier]["payments"] == 0
        assert r[tier]["share"] is None
        assert r[tier]["fraud_rate"] is None
        assert r[tier]["confidence_95"]["share"] is None


def test_tier_values_are_exact_decimal_sums():
    r = decision_tier_report([(0, "REVIEW", 0.1), (0, "REVIEW", 0.2)])
    assert r["REVIEW"]["legitimate_value"] == 0.3


@pytest.mark.parametrize("decision", ["DECLINE", "", "flagged"])
def test_unknown_decision_is_rejected(decision):
    with pytest.raises(ValueError, match="unknown decision"):
        decision_tier_report([(0, decision, 1.0)])


def test_negative_or_non_finite_amount_is_rejected():
    with pytest.raises(ValueError):
        decision_tier_report([(0, "APPROVE", -1.0)])
    with pytest.raises(ValueError):
        decision_tier_report([(0, "APPROVE", float("nan"))])


def test_tiers_reconcile_with_the_binary_and_value_reports():
    """REVIEW + BLOCK is exactly the "flagged" side of the binary reports."""
    rows = [
        (1, "BLOCK", 900.0),
        (0, "REVIEW", 40.0),
        (1, "REVIEW", 60.0),
        (1, "APPROVE", 7.0),
        (0, "APPROVE", 3.0),
    ]
    tiers = decision_tier_report(rows)
    binary = outcome_report((label, int(d != "APPROVE")) for label, d, _ in rows)
    value = value_report((label, int(d != "APPROVE"), amount) for label, d, amount in rows)
    flagged = [tiers["REVIEW"], tiers["BLOCK"]]
    assert sum(t["fraud_count"] for t in flagged) == binary["confusion"]["true_positive"]
    assert sum(t["legitimate_count"] for t in flagged) == binary["confusion"]["false_positive"]
    assert tiers["APPROVE"]["fraud_count"] == binary["confusion"]["false_negative"]
    assert sum(t["fraud_value"] for t in flagged) == value["fraud_value_flagged"]
    assert sum(t["legitimate_value"] for t in flagged) == value["legitimate_value_flagged"]
    assert tiers["APPROVE"]["fraud_value"] == value["fraud_value_missed"]


def test_golden_fixture_report_tiers_match_the_rows_and_the_decision_counts():
    report = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    tiers = report["by_decision"]
    for tier in DECISION_TIERS:
        assert tiers[tier]["payments"] == report["decisions"].get(tier, 0)
    assert sum(t["payments"] for t in tiers.values()) == report["transactions"]
    confusion = report["confusion"]
    assert tiers["APPROVE"]["fraud_count"] == confusion["false_negative"]
    assert tiers["APPROVE"]["legitimate_count"] == confusion["true_negative"]
    assert (
        tiers["REVIEW"]["fraud_count"] + tiers["BLOCK"]["fraud_count"]
        == (confusion["true_positive"])
    )
    with FIXTURE_PATH.open(newline="", encoding="utf-8") as handle:
        total = sum(float(row["amount"]) for row in csv.DictReader(handle))
    tier_total = sum(t["fraud_value"] + t["legitimate_value"] for t in tiers.values())
    assert tier_total == pytest.approx(total)
