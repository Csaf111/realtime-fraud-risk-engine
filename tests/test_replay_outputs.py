"""All-or-nothing outputs of the PaySim pre-authorisation replay.

A replay that fails (a transport outage, a ``409``, a malformed row, an interrupt) must not
leave a partial event log behind, and must not truncate the event log or report of an
earlier good run: the docs promise a failed replay "writes no report", and a half-written
event log beside an older report would silently disagree with it. Both files are staged
beside their targets and renamed into place only after every row has been scored, the
report last. Colliding paths (event log = dataset, event log = report) fail before the
first request.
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
    check_output_paths,
    render_report,
    run,
    staged_output,
)

ROOT = Path(__file__).resolve().parent.parent
GOLDEN_PATH = FIXTURE_PATH.with_name("paysim_preauth_fixture.report.json")
KEY = b"fixture-only-pseudonymisation-key-not-a-secret"
CODE = {"revision": None, "dirty": None}
PREVIOUS_EVENTS = '{"previous":"good run"}\n'
PREVIOUS_REPORT = '{"previous": "good report"}\n'


class FailingAtService(InProcessService):
    """The real in-process app, failing with ``error`` on the ``at``-th scoring call."""

    def __init__(self, at: int, error: BaseException) -> None:
        super().__init__()
        self._at = at
        self._error = error
        self.calls = 0

    def post_score(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.calls += 1
        if self.calls == self._at:
            raise self._error
        return super().post_score(payload)


class RecordingService(InProcessService):
    """The real in-process app, recording what the output directory held at each call."""

    def __init__(self, directory: Path) -> None:
        super().__init__()
        self._directory = directory
        self.listings: list[list[str]] = []

    def post_score(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.listings.append(sorted(p.name for p in self._directory.iterdir()))
        return super().post_score(payload)


def _seed(tmp_path: Path) -> tuple[Path, Path]:
    events, report = tmp_path / "events.jsonl", tmp_path / "report.json"
    events.write_text(PREVIOUS_EVENTS, encoding="utf-8")
    report.write_text(PREVIOUS_REPORT, encoding="utf-8")
    return events, report


def _leftovers(directory: Path) -> list[str]:
    return sorted(p.name for p in directory.iterdir() if p.name.endswith(".partial"))


# --- run() -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("scoring API returned HTTP 409: conflict"),
        KeyboardInterrupt(),
    ],
    ids=["final-error", "interrupt"],
)
def test_a_failed_replay_leaves_earlier_outputs_untouched(
    tmp_path: Path, error: BaseException
) -> None:
    events, report = _seed(tmp_path)
    with FailingAtService(at=10, error=error) as service, pytest.raises(type(error)):
        run(
            FIXTURE_PATH, events, "", None, KEY, None, CODE,
            service=service, report_path=report,
        )  # fmt: skip
    assert service.calls == 10  # rows 1-9 were scored and staged before the failure
    assert events.read_text(encoding="utf-8") == PREVIOUS_EVENTS
    assert report.read_text(encoding="utf-8") == PREVIOUS_REPORT
    assert _leftovers(tmp_path) == []


def test_a_failed_first_replay_creates_no_outputs(tmp_path: Path) -> None:
    out = tmp_path / "artifacts"
    with (
        FailingAtService(at=3, error=RuntimeError("HTTP 500")) as service,
        pytest.raises(RuntimeError),
    ):
        run(
            FIXTURE_PATH, out / "events.jsonl", "", None, KEY, None, CODE,
            service=service, report_path=out / "report.json",
        )  # fmt: skip
    assert list(out.iterdir()) == []


def test_a_bad_row_after_scoring_started_leaves_no_partial_log(tmp_path: Path) -> None:
    source = tmp_path / "bad.csv"
    with FIXTURE_PATH.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rows[4]["type"] = "WIRE"  # file line 6: five rows are scored before it
    with source.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    events = tmp_path / "events.jsonl"
    with InProcessService() as service, pytest.raises(ValueError, match="line 6"):
        run(source, events, "", None, KEY, None, CODE, service=service)
    assert not events.exists()
    assert _leftovers(tmp_path) == []


def test_outputs_appear_only_after_the_last_row_and_match_the_golden(tmp_path: Path) -> None:
    events, report_path = _seed(tmp_path)
    with RecordingService(tmp_path) as service:
        report = run(
            FIXTURE_PATH, events, "", None, KEY, None, CODE,
            service=service, report_path=report_path,
        )  # fmt: skip
    # While scoring, the previous outputs stay in place beside one staging file.
    staging = f".events.jsonl.{os.getpid()}.partial"
    assert service.listings == [[staging, "events.jsonl", "report.json"]] * 26
    assert report_path.read_text(encoding="utf-8") == GOLDEN_PATH.read_text(encoding="utf-8")
    assert render_report(report) == GOLDEN_PATH.read_text(encoding="utf-8")
    rows = [json.loads(line) for line in events.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 26
    assert _leftovers(tmp_path) == []


def test_without_a_report_path_only_the_event_log_is_published(tmp_path: Path) -> None:
    events = tmp_path / "events.jsonl"
    with InProcessService() as service:
        run(FIXTURE_PATH, events, "", None, KEY, 4, CODE, service=service)
    assert len(events.read_text(encoding="utf-8").splitlines()) == 4
    assert sorted(p.name for p in tmp_path.iterdir()) == ["events.jsonl"]


@pytest.mark.parametrize(
    ("output", "report", "message"),
    [
        ("dataset.csv", "report.json", "--output and input must be different files"),
        ("events.jsonl", "dataset.csv", "--report and input must be different files"),
        ("same.json", "same.json", "--report and --output must be different files"),
        ("events.jsonl", "sub/../events.jsonl", "--report and --output must be different"),
    ],
)
def test_colliding_paths_fail_before_anything_is_scored(
    tmp_path: Path, output: str, report: str, message: str
) -> None:
    dataset = tmp_path / "dataset.csv"
    dataset.write_bytes(FIXTURE_PATH.read_bytes())
    (tmp_path / "sub").mkdir()
    with FailingAtService(at=1, error=AssertionError("scored")) as service:
        with pytest.raises(ValueError, match=message):
            run(
                dataset, tmp_path / output, "", None, KEY, None, CODE,
                service=service, report_path=tmp_path / report,
            )  # fmt: skip
        assert service.calls == 0
    assert dataset.read_bytes() == FIXTURE_PATH.read_bytes()


def test_check_output_paths_accepts_distinct_files(tmp_path: Path) -> None:
    check_output_paths(tmp_path / "in.csv", tmp_path / "e.jsonl", tmp_path / "r.json")
    check_output_paths(tmp_path / "in.csv", tmp_path / "e.jsonl", None)


def test_staged_output_publishes_atomically_or_not_at_all(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "out.txt"
    with staged_output(target) as (staging, publish):
        assert staging.parent == target.parent
        staging.write_text("new", encoding="utf-8")
        assert not target.exists()
        publish()
    assert target.read_text(encoding="utf-8") == "new"

    with staged_output(target) as (staging, _publish):
        staging.write_text("never published", encoding="utf-8")
    assert target.read_text(encoding="utf-8") == "new"
    assert _leftovers(target.parent) == []


def test_staged_output_never_overwrites_a_foreign_staging_file(tmp_path: Path) -> None:
    target = tmp_path / "out.txt"
    foreign = tmp_path / f".out.txt.{os.getpid()}.partial"
    foreign.write_text("someone else's", encoding="utf-8")
    with pytest.raises(FileExistsError), staged_output(target):
        pass  # pragma: no cover - the staging file cannot be claimed
    assert foreign.read_text(encoding="utf-8") == "someone else's"


# --- CLI ---------------------------------------------------------------------------------


def test_cli_failure_keeps_the_previous_report_and_event_log(tmp_path: Path) -> None:
    events, report = _seed(tmp_path)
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
            str(events),
            "--report",
            str(report),
        ],
        cwd=ROOT,
        env={**os.environ, "FRE_REPLAY_HMAC_KEY": KEY.decode()},
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert completed.returncode == 1
    assert events.read_text(encoding="utf-8") == PREVIOUS_EVENTS
    assert report.read_text(encoding="utf-8") == PREVIOUS_REPORT
    assert _leftovers(tmp_path) == []


def test_cli_refuses_an_event_log_on_the_report_path(tmp_path: Path) -> None:
    same = tmp_path / "out.json"
    completed = subprocess.run(
        [
            sys.executable,
            "scripts/replay_paysim_preauth.py",
            "--in-process",
            "--output",
            str(same),
            "--report",
            str(same),
        ],
        cwd=ROOT,
        env={**os.environ, "FRE_REPLAY_HMAC_KEY": KEY.decode()},
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert completed.returncode == 1
    assert "--report and --output must be different files" in completed.stderr
    assert not same.exists()
