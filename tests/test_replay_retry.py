"""Transport-failure semantics of the PaySim pre-authorisation replay (issue #77, slice 3).

A transient failure (``429`` / ``502`` / ``503`` / ``504``, connection error, timeout) is
retried a bounded number of times with the *identical* payload and ``transaction_id``. A
lost response can hide a committed result, so the resend must be absorbed by the API's
idempotency: the real ``/v2`` app replays the original decision and velocity is recorded
once. Anything else (``4xx`` such as ``409``, an invalid body) fails at once, and exhausted
retries fail the run without a report; a row is never silently skipped.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import urllib.error
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from scripts.replay_paysim_preauth import (
    FIXTURE_PATH,
    HttpService,
    InProcessService,
    RetryPolicy,
    TransientScoringError,
    post_score,
    run,
    score_with_retry,
)

ROOT = Path(__file__).resolve().parent.parent
GOLDEN_PATH = FIXTURE_PATH.with_name("paysim_preauth_fixture.report.json")
KEY = b"fixture-only-pseudonymisation-key-not-a-secret"
CODE = {"revision": None, "dirty": None}
PAYLOAD = {"transaction_id": "paysim-000000000002", "amount": 1.0}
OK = {"decision": "APPROVE", "risk_score": 0.0, "model_version": "preauth-v2", "rule_hits": []}


class Sleeps(list[float]):
    def __call__(self, seconds: float) -> None:
        self.append(seconds)


class LostResponseService(InProcessService):
    """The real in-process app, but the response to the first delivery of selected rows is
    lost *after* the app committed it (the worst case for a retry)."""

    def __init__(self, lose: set[str]) -> None:
        super().__init__()
        self._lose = set(lose)
        self.deliveries: list[str] = []

    def post_score(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.deliveries.append(payload["transaction_id"])
        result = super().post_score(payload)
        if payload["transaction_id"] in self._lose:
            self._lose.discard(payload["transaction_id"])
            raise TransientScoringError("scoring API unavailable: read timed out")
        return result


class StatusThenOkService(InProcessService):
    """Answers ``status`` (before the app sees the request) ``failures`` times per row."""

    def __init__(self, status: int, failures: int) -> None:
        super().__init__()
        self._status = status
        self._failures = failures
        self._seen: dict[str, int] = {}

    def post_score(self, payload: dict[str, Any]) -> dict[str, Any]:
        seen = self._seen.get(payload["transaction_id"], 0)
        self._seen[payload["transaction_id"]] = seen + 1
        if seen < self._failures:
            error = TransientScoringError if self._status in {429, 502, 503, 504} else RuntimeError
            raise error(f"scoring API returned HTTP {self._status}: injected")
        return super().post_score(payload)


def _render(report: dict[str, Any]) -> str:
    return json.dumps(report, indent=2) + "\n"


# --- score_with_retry --------------------------------------------------------------------


def test_transient_failures_are_retried_with_the_identical_payload_and_backoff() -> None:
    sent: list[dict[str, Any]] = []
    outcomes: list[Any] = [TransientScoringError("503"), TransientScoringError("timeout"), OK]

    def send(payload: dict[str, Any]) -> dict[str, Any]:
        sent.append(payload)
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return dict(outcome)

    sleeps = Sleeps()
    result, retries = score_with_retry(send, PAYLOAD, RetryPolicy(3, 0.25), sleeps)
    assert result == OK
    assert retries == 2
    assert sleeps == [0.25, 0.5]
    assert all(payload is PAYLOAD for payload in sent)


def test_exhausted_retries_fail_closed_naming_the_transaction() -> None:
    send = MagicMock(side_effect=TransientScoringError("HTTP 503"))
    sleeps = Sleeps()
    with pytest.raises(RuntimeError, match=r"paysim-000000000002.*after 3 attempt") as caught:
        score_with_retry(send, PAYLOAD, RetryPolicy(3, 1.0), sleeps)
    assert not isinstance(caught.value, TransientScoringError)
    assert send.call_count == 3
    assert sleeps == [1.0, 2.0]


@pytest.mark.parametrize("error", [RuntimeError("HTTP 409: conflict"), ValueError("bad body")])
def test_permanent_errors_are_never_retried(error: Exception) -> None:
    send = MagicMock(side_effect=error)
    sleeps = Sleeps()
    with pytest.raises(type(error)):
        score_with_retry(send, PAYLOAD, RetryPolicy(5, 1.0), sleeps)
    assert send.call_count == 1
    assert sleeps == []


def test_a_single_attempt_policy_disables_retries() -> None:
    send = MagicMock(side_effect=TransientScoringError("HTTP 503"))
    with pytest.raises(RuntimeError, match="after 1 attempt"):
        score_with_retry(send, PAYLOAD, RetryPolicy(1, 1.0), Sleeps())
    assert send.call_count == 1


@pytest.mark.parametrize(
    ("attempts", "backoff"), [(0, 0.5), (-1, 0.5), (3, -0.1), (3, float("nan"))]
)
def test_invalid_retry_policies_are_rejected(attempts: int, backoff: float) -> None:
    with pytest.raises(ValueError):
        RetryPolicy(attempts, backoff)


# --- HTTP error classification -----------------------------------------------------------


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        "http://api/v2/score",
        code,
        "error",
        None,
        io.BytesIO(b'{"detail":"x"}'),  # type: ignore[arg-type]
    )


@pytest.mark.parametrize(
    "failure",
    [
        _http_error(429),
        _http_error(502),
        _http_error(503),
        _http_error(504),
        urllib.error.URLError("connection refused"),
        TimeoutError("read timed out"),
        ConnectionResetError("reset by peer"),
    ],
)
def test_transient_transport_failures_are_classified_as_retryable(failure: Exception) -> None:
    with (
        patch("scripts.replay_paysim_preauth.urllib.request.urlopen", side_effect=failure),
        pytest.raises(TransientScoringError),
    ):
        post_score("http://api", PAYLOAD, None)


@pytest.mark.parametrize("code", [400, 401, 403, 409, 413, 422, 500])
def test_client_errors_and_server_bugs_are_final(code: int) -> None:
    with (
        patch(
            "scripts.replay_paysim_preauth.urllib.request.urlopen",
            side_effect=_http_error(code),
        ),
        pytest.raises(RuntimeError, match=f"HTTP {code}") as caught,
    ):
        post_score("http://api", PAYLOAD, None)
    assert not isinstance(caught.value, TransientScoringError)


def test_http_service_passes_its_timeout_and_key_to_every_request() -> None:
    response = MagicMock()
    response.__enter__.return_value.read.return_value = json.dumps(OK).encode()
    with patch(
        "scripts.replay_paysim_preauth.urllib.request.urlopen", return_value=response
    ) as urlopen:
        service = HttpService("http://api:8000/", "scoring-key", timeout=2.5)
        assert service.post_score(PAYLOAD) == OK
    request = urlopen.call_args.args[0]
    assert request.full_url == "http://api:8000/v2/score"
    assert request.get_header("Authorization") == "Bearer scoring-key"
    assert urlopen.call_args.kwargs["timeout"] == 2.5
    assert service.transport == "http"


# --- through the real /v2 app ------------------------------------------------------------


def test_lost_responses_are_absorbed_by_idempotency_on_the_served_path(
    tmp_path: Path,
) -> None:
    """Responses lost after commit, retried: same report, same events, velocity once."""
    lose = {f"paysim-{row:012d}" for row in (2, 11, 16, 18, 21, 27)}
    sleeps = Sleeps()
    with LostResponseService(lose) as flaky:
        report = run(
            FIXTURE_PATH, tmp_path / "flaky.jsonl", "", None, KEY, None, CODE,
            service=flaky, sleep=sleeps,
        )  # fmt: skip
        assert flaky.idempotent_replays == len(lose)
        assert len(flaky.deliveries) == 26 + len(lose)
    with InProcessService() as clean:
        clean_report = run(
            FIXTURE_PATH, tmp_path / "clean.jsonl", "", None, KEY, None, CODE, service=clean
        )
    assert sleeps == [RetryPolicy().backoff_s] * len(lose)
    # Byte-identical to an undisturbed run and to the committed golden: the burst (rows
    # 18-21) and fan-in (rows 11-16) velocity rules saw every transaction exactly once.
    assert _render(report) == _render(clean_report) == GOLDEN_PATH.read_text(encoding="utf-8")
    assert (tmp_path / "flaky.jsonl").read_bytes() == (tmp_path / "clean.jsonl").read_bytes()


def test_transient_rejections_before_the_app_are_retried_to_the_same_result(
    tmp_path: Path,
) -> None:
    with StatusThenOkService(503, failures=2) as service:
        report = run(
            FIXTURE_PATH, tmp_path / "e.jsonl", "", None, KEY, None, CODE,
            service=service, sleep=Sleeps(),
        )  # fmt: skip
        assert service.idempotent_replays == 0
    assert _render(report) == GOLDEN_PATH.read_text(encoding="utf-8")


def test_an_outage_longer_than_the_policy_fails_the_run(tmp_path: Path) -> None:
    with (
        StatusThenOkService(503, failures=3) as service,
        pytest.raises(RuntimeError, match=r"paysim-000000000002: .*after 3 attempt"),
    ):
        run(
            FIXTURE_PATH, tmp_path / "e.jsonl", "", None, KEY, None, CODE,
            service=service, sleep=Sleeps(),
        )  # fmt: skip


def test_a_conflict_is_not_retried(tmp_path: Path) -> None:
    sleeps = Sleeps()
    with (
        StatusThenOkService(409, failures=1) as service,
        pytest.raises(RuntimeError, match="HTTP 409"),
    ):
        run(
            FIXTURE_PATH, tmp_path / "e.jsonl", "", None, KEY, None, CODE,
            service=service, sleep=sleeps,
        )  # fmt: skip
    assert sleeps == []


def test_the_retry_policy_is_recorded_in_the_manifest(tmp_path: Path) -> None:
    with InProcessService() as service:
        report = run(
            FIXTURE_PATH, tmp_path / "e.jsonl", "", None, KEY, 3, CODE,
            service=service, retry=RetryPolicy(5, 0.0),
        )  # fmt: skip
    retry = report["manifest"]["replay"]["retry"]
    assert retry["max_attempts"] == 5
    assert retry["backoff_s"] == 0.0
    assert "HTTP 503" in retry["retry_on"]
    assert "HTTP 409" not in retry["retry_on"]


# --- CLI ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--max-attempts", "0"], "invalid retry policy"),
        (["--retry-backoff", "-1"], "invalid retry policy"),
        (["--timeout", "0"], "--timeout must be positive"),
    ],
)
def test_cli_rejects_invalid_transport_options(flags: list[str], message: str) -> None:
    completed = subprocess.run(
        [sys.executable, "scripts/replay_paysim_preauth.py", "--in-process", *flags],
        cwd=ROOT,
        env={**os.environ, "FRE_REPLAY_HMAC_KEY": KEY.decode()},
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert completed.returncode == 2
    assert message in completed.stderr


def test_cli_fails_closed_without_a_report_when_the_api_is_unreachable(tmp_path: Path) -> None:
    report_path = tmp_path / "report.json"
    completed = subprocess.run(
        [
            sys.executable,
            "scripts/replay_paysim_preauth.py",
            str(FIXTURE_PATH),
            "--endpoint",
            "http://127.0.0.1:9",  # discard port: nothing listens
            "--timeout",
            "1",
            "--output",
            str(tmp_path / "events.jsonl"),
            "--report",
            str(report_path),
        ],
        cwd=ROOT,
        env={**os.environ, "FRE_REPLAY_HMAC_KEY": KEY.decode()},
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert completed.returncode == 1
    assert "replay failed" in completed.stderr
    assert not report_path.exists()
