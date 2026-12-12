"""Fixture-backed replay through the real FastAPI ``/v2`` app (issue #77, slice 2).

The committed synthetic fixture (``tests/fixtures/paysim_preauth_fixture.csv``, not PaySim
data) is replayed against a freshly built in-process app with isolated in-memory velocity
and idempotency state, so CI exercises the whole decision path (strict request schema,
rules, velocity, idempotency) without a server or the PaySim download.

Regenerate the golden report after an intentional rule or fixture change with
``FRE_UPDATE_GOLDEN=1 pytest tests/test_replay_fixture.py`` and review the diff.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from scripts.replay_paysim_preauth import (
    FIXTURE_PATH,
    InProcessService,
    run,
    tokenise,
)

from fraud_engine.preauth_rules import preauth_rulebook

ROOT = Path(__file__).resolve().parent.parent
GOLDEN_PATH = FIXTURE_PATH.with_name("paysim_preauth_fixture.report.json")
KEY = b"fixture-only-pseudonymisation-key-not-a-secret"
# The golden report is independent of the checkout; the CLI records the real revision.
CODE = {"revision": None, "dirty": None}
CONTRACT_FIELDS = {
    "transaction_id",
    "step",
    "type",
    "amount",
    "nameOrig",
    "available_balance",
    "nameDest",
}


class RecordingService(InProcessService):
    """The real in-process app, also keeping every payload it was sent."""

    def __init__(self) -> None:
        super().__init__()
        self.payloads: list[dict[str, Any]] = []

    def post_score(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.payloads.append(dict(payload))
        return super().post_score(payload)


def _render(report: dict[str, Any]) -> str:
    """Exactly what the CLI writes to ``--report``."""
    return json.dumps(report, indent=2) + "\n"


def _replay(
    service: InProcessService, tmp_path: Path, name: str, source: Path = FIXTURE_PATH
) -> tuple[dict[str, Any], str]:
    events = tmp_path / f"{name}.jsonl"
    report = run(source, events, "", None, KEY, None, CODE, service=service)
    return report, events.read_text(encoding="utf-8")


def test_fixture_report_matches_the_committed_golden_byte_for_byte(tmp_path: Path) -> None:
    with InProcessService() as service:
        report, _ = _replay(service, tmp_path, "golden")
    rendered = _render(report)
    if os.getenv("FRE_UPDATE_GOLDEN") == "1":  # pragma: no cover - maintainer workflow
        GOLDEN_PATH.write_text(rendered, encoding="utf-8")
    assert rendered == GOLDEN_PATH.read_text(encoding="utf-8"), (
        "fixture replay report changed; if intentional, regenerate with "
        "FRE_UPDATE_GOLDEN=1 pytest tests/test_replay_fixture.py and review the diff"
    )


def test_fixture_exercises_every_decision_rule_and_undefined_metric(tmp_path: Path) -> None:
    with InProcessService() as service:
        report, events = _replay(service, tmp_path, "coverage")
    rows = [json.loads(line) for line in events.splitlines()]
    assert report["transactions"] == len(rows) == 26
    assert set(report["decisions"]) == {"APPROVE", "REVIEW", "BLOCK"}
    confusion = report["confusion"]
    assert all(confusion[cell] > 0 for cell in confusion), confusion
    # Every transaction type is present; types with no fraud / no flags keep null metrics.
    assert set(report["by_transaction_type"]) == {
        "CASH_IN",
        "CASH_OUT",
        "DEBIT",
        "PAYMENT",
        "TRANSFER",
    }
    assert report["by_transaction_type"]["CASH_IN"]["recall"] is None
    assert report["by_transaction_type"]["CASH_IN"]["precision"] is None
    # Velocity rules fire on the served path: the 4th burst cash-out (P005 adds 0.10) and
    # the 6th fan-in to the mule (P006 adds 0.15) score above their otherwise-identical peers.
    burst = [r["risk_score"] for r in rows if 18 <= r["source_row"] <= 21]
    assert burst[3] > burst[0] == burst[1] == burst[2]
    fan_in = [r["risk_score"] for r in rows if 11 <= r["source_row"] <= 16]
    assert fan_in[5] > fan_in[0]
    manifest = report["manifest"]
    assert manifest["replay"]["transport"] == InProcessService.transport
    assert manifest["replay"]["scoring_endpoint"] == "/v2/score"
    assert manifest["service"]["rule_codes"] == sorted(r["code"] for r in preauth_rulebook())


def test_fresh_services_reproduce_identical_reports_and_events(tmp_path: Path) -> None:
    with InProcessService() as first:
        report_a, events_a = _replay(first, tmp_path, "a")
    with InProcessService() as second:
        report_b, events_b = _replay(second, tmp_path, "b")
    assert _render(report_a) == _render(report_b)
    assert events_a == events_b


def test_only_decision_time_fields_reach_the_real_endpoint(tmp_path: Path) -> None:
    with RecordingService() as service:
        _replay(service, tmp_path, "contract")
    assert len(service.payloads) == 26
    raw_ids = set()
    with FIXTURE_PATH.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            raw_ids.update({row["nameOrig"], row["nameDest"]})
    for payload in service.payloads:
        assert set(payload) == CONTRACT_FIELDS
        assert not raw_ids & {payload["nameOrig"], payload["nameDest"]}


def test_redelivered_fixture_replays_without_mutating_velocity(tmp_path: Path) -> None:
    """At-least-once redelivery of every row returns the original results and leaves the
    velocity state exactly as one delivery would."""
    probe = {
        "transaction_id": "probe-after-replay",
        "step": 6,
        "type": "TRANSFER",
        "amount": 100.0,
        "nameOrig": "probe-origin",
        "available_balance": 10_000.0,
        "nameDest": "probe-destination",
    }
    burst_probe = {**probe, "nameOrig": _token("C9000000050")}  # 4 prior debits in-window
    with InProcessService() as once:
        _, events_once = _replay(once, tmp_path, "once")
        probe_once = once.post_score(burst_probe)
    with InProcessService() as twice:
        _, events_first = _replay(twice, tmp_path, "first")
        _, events_again = _replay(twice, tmp_path, "again")
        assert twice.idempotent_replays == 26
        probe_twice = twice.post_score(burst_probe)
    assert events_first == events_again == events_once
    assert "P005" in _codes(probe_once)
    # Velocity counts are only compared through a binary threshold rule, so also pin the
    # exact snapshot: double-recorded velocity would be a different (larger) count.
    assert probe_twice == {**probe_once, "latency_ms": probe_twice["latency_ms"]}


def test_reused_transaction_id_with_a_different_payload_conflicts(tmp_path: Path) -> None:
    altered = tmp_path / "altered.csv"
    with FIXTURE_PATH.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fields = list(reader.fieldnames or [])
    rows[0]["amount"] = "43.10"  # same source row => same transaction_id, new payload
    with altered.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with InProcessService() as service:
        _replay(service, tmp_path, "original")
        with pytest.raises(RuntimeError, match="HTTP 409"):
            _replay(service, tmp_path, "altered", source=altered)


def test_cli_in_process_defaults_to_the_fixture(tmp_path: Path) -> None:
    report_path = tmp_path / "report.json"
    env = {**os.environ, "FRE_REPLAY_HMAC_KEY": KEY.decode(), "FRE_API_KEY": "ignored"}
    completed = subprocess.run(
        [
            sys.executable,
            "scripts/replay_paysim_preauth.py",
            "--in-process",
            "--output",
            str(tmp_path / "events.jsonl"),
            "--report",
            str(report_path),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    written = json.loads(report_path.read_text(encoding="utf-8"))
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    # Identical to the golden apart from the code block, which records this checkout.
    written["manifest"].pop("code")
    golden["manifest"].pop("code")
    assert written == golden
    assert written["manifest"]["replay"]["api_key_used"] is False


def test_cli_requires_a_csv_without_in_process(tmp_path: Path) -> None:
    completed = subprocess.run(
        [sys.executable, "scripts/replay_paysim_preauth.py"],
        cwd=ROOT,
        env={**os.environ, "FRE_REPLAY_HMAC_KEY": KEY.decode()},
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert completed.returncode == 2
    assert "CSV path is required" in completed.stderr


def _token(raw: str) -> str:
    return tokenise(raw, KEY)


def _codes(result: dict[str, Any]) -> set[str]:
    return {str(hit["code"]) for hit in result["rule_hits"]}
