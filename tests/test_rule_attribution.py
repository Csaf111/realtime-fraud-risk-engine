"""Per-rule attribution (``by_rule``): how often each v2 rule fires and what it fires on."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from scripts.replay_paysim_preauth import (
    FIXTURE_PATH,
    InProcessService,
    check_rulebook,
    check_score_response,
    rule_hit_codes,
    run,
)

from fraud_engine.evaluation import DECISION_TIERS, rule_attribution_report, wilson_interval
from fraud_engine.preauth_rules import preauth_rulebook

GOLDEN_PATH = FIXTURE_PATH.with_name("paysim_preauth_fixture.report.json")
KEY = b"fixture-only-pseudonymisation-key-not-a-secret"
CODE = {"revision": None, "dirty": None}


def test_counts_rates_values_and_tiers_per_rule() -> None:
    r = rule_attribution_report(
        [
            (1, "BLOCK", 500.0, ["A", "B"]),
            (0, "REVIEW", 100.0, ["A"]),
            (1, "REVIEW", 50.0, ["B"]),
            (0, "APPROVE", 10.0, ["A"]),
            (0, "APPROVE", 20.0, []),
        ],
        ["B", "A", "C"],
    )
    assert list(r) == ["B", "A", "C"]  # rulebook order, not alphabetical
    a = r["A"]
    assert (a["fired"], a["fraud_count"], a["legitimate_count"]) == (3, 1, 2)
    assert a["fire_rate"] == pytest.approx(3 / 5)
    assert a["fraud_rate"] == pytest.approx(1 / 3)
    assert a["fraud_coverage"] == 0.5
    assert (a["fraud_value"], a["legitimate_value"]) == (500.0, 110.0)
    assert a["fraud_value_coverage"] == pytest.approx(500 / 550)
    assert a["by_decision"] == {"APPROVE": 1, "REVIEW": 1, "BLOCK": 1}
    assert a["confidence_95"]["fraud_rate"] == list(wilson_interval(1, 3) or ())
    b = r["B"]
    assert (b["fired"], b["fraud_rate"], b["fraud_coverage"]) == (2, 1.0, 1.0)
    assert b["fraud_value_coverage"] == 1.0


def test_silent_rule_and_no_fraud_keep_undefined_rates_null() -> None:
    r = rule_attribution_report([(0, "APPROVE", 5.0, ["A"])], ["A", "Z"])
    assert r["A"]["fraud_coverage"] is None  # no fraud at all
    assert r["A"]["fraud_value_coverage"] is None
    assert r["A"]["fraud_rate"] == 0.0  # fired once, on a legitimate payment
    z = r["Z"]
    assert (z["fired"], z["fire_rate"], z["fraud_rate"]) == (0, 0.0, None)
    assert z["by_decision"] == dict.fromkeys(DECISION_TIERS, 0)
    assert z["confidence_95"]["fraud_rate"] is None


def test_no_payments_leaves_every_rate_null() -> None:
    entry = rule_attribution_report([], ["A"])["A"]
    assert entry["fired"] == 0
    assert entry["fire_rate"] is None
    assert entry["confidence_95"] == {
        "method": "wilson",
        "fire_rate": None,
        "fraud_rate": None,
        "fraud_coverage": None,
    }


@pytest.mark.parametrize(
    ("rows", "codes", "message"),
    [
        ([(1, "BLOCK", 1.0, ["X"])], ["A"], "not in the rulebook"),
        ([(1, "BLOCK", 1.0, ["A", "A"])], ["A"], "duplicate rule code"),
        ([(1, "DECLINE", 1.0, ["A"])], ["A"], "unknown decision"),
        ([], ["A", "A"], "unique"),
        ([(1, "BLOCK", -1.0, ["A"])], ["A"], "non-negative"),
    ],
)
def test_inconsistent_input_fails_closed(rows: list[Any], codes: list[str], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        rule_attribution_report(rows, codes)


@pytest.mark.parametrize(
    "hits",
    [None, "P001", [None], [{}], [{"code": ""}], [{"code": 7}], [{"code": "P1"}, {"code": "P1"}]],
)
def test_score_response_needs_well_formed_rule_hits(hits: Any) -> None:
    body = {"decision": "REVIEW", "risk_score": 0.5, "model_version": "v2"}
    if hits is not None:
        body["rule_hits"] = hits
    with pytest.raises(RuntimeError, match="rule"):
        check_score_response(body)


def test_rule_hit_codes_keep_response_order() -> None:
    body = {"rule_hits": [{"code": "P004", "points": 20}, {"code": "P001"}]}
    assert rule_hit_codes(body) == ["P004", "P001"]


def test_rulebook_with_duplicate_codes_is_refused() -> None:
    with pytest.raises(RuntimeError, match="duplicate"):
        check_rulebook([{"code": "P001"}, {"code": "P001"}])


class RogueRuleService(InProcessService):
    """The real app, but one response claims a rule the pinned rulebook never listed."""

    def post_score(self, payload: dict[str, Any]) -> dict[str, Any]:
        result = super().post_score(payload)
        if payload["transaction_id"].endswith("05"):
            result["rule_hits"] = [*result["rule_hits"], {"code": "P999"}]
        return result


def test_replay_fails_closed_on_a_rule_outside_the_pinned_rulebook(tmp_path: Path) -> None:
    with RogueRuleService() as service, pytest.raises(RuntimeError, match="P999"):
        run(FIXTURE_PATH, tmp_path / "e.jsonl", "", None, KEY, None, CODE, service=service)


def test_fixture_by_rule_reconciles_with_the_event_log(tmp_path: Path) -> None:
    events = tmp_path / "events.jsonl"
    with InProcessService() as service:
        report = run(FIXTURE_PATH, events, "", None, KEY, None, CODE, service=service)
    rows = [json.loads(line) for line in events.read_text(encoding="utf-8").splitlines()]
    by_rule = report["by_rule"]
    assert list(by_rule) == [rule["code"] for rule in preauth_rulebook()]
    total_fraud = sum(r["is_fraud"] for r in rows)
    for code, entry in by_rule.items():
        fired = [r for r in rows if code in r["rule_codes"]]
        assert entry["fired"] == len(fired)
        assert entry["fraud_count"] == sum(r["is_fraud"] for r in fired)
        assert entry["fraud_count"] + entry["legitimate_count"] == entry["fired"]
        assert sum(entry["by_decision"].values()) == entry["fired"]
        for tier in DECISION_TIERS:
            assert entry["by_decision"][tier] == sum(r["decision"] == tier for r in fired)
        assert entry["fraud_coverage"] == pytest.approx(entry["fraud_count"] / total_fraud)
    # Every rule fires at least once on the fixture, and nothing is flagged without a rule.
    assert all(entry["fired"] > 0 for entry in by_rule.values())
    for r in rows:
        if r["decision"] != "APPROVE":
            assert r["rule_codes"], r
    assert report["by_rule"] == json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))["by_rule"]
