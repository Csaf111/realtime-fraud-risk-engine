"""Time-slice stability (``by_time_slice``): does a headline rate hold across the replay?"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from scripts.replay_paysim_preauth import FIXTURE_PATH, InProcessService, run

from fraud_engine.evaluation import (
    DEFAULT_SLICE_STEPS,
    outcome_report,
    time_slice_report,
    value_report,
)

ROOT = Path(__file__).resolve().parent.parent
GOLDEN_PATH = FIXTURE_PATH.with_name("paysim_preauth_fixture.report.json")
KEY = b"fixture-only-pseudonymisation-key-not-a-secret"
CODE = {"revision": None, "dirty": None}


def test_windows_align_to_the_first_step_and_match_the_overall_contract() -> None:
    rows = [
        (5, 1, 1, 100.0),
        (6, 0, 0, 10.0),
        (7, 1, 0, 50.0),  # second window starts at 5 + 2
        (8, 0, 1, 20.0),
    ]
    r = time_slice_report(rows, slice_steps=2)
    assert r["slice_steps"] == 2
    first, second = r["slices"]
    assert (first["first_step"], first["last_step"]) == (5, 6)
    assert (second["first_step"], second["last_step"]) == (7, 8)
    expected = outcome_report([(1, 1), (0, 0)])
    assert {k: first[k] for k in expected} == expected
    assert first["value"] == value_report([(1, 1, 100.0), (0, 0, 10.0)])
    assert (second["precision"], second["recall"]) == (0.0, 0.0)


def test_gaps_are_listed_as_empty_windows_with_null_rates() -> None:
    r = time_slice_report([(0, 1, 1, 1.0), (9, 0, 0, 1.0)], slice_steps=3)
    assert [(s["first_step"], s["transactions"]) for s in r["slices"]] == [
        (0, 1),
        (3, 0),
        (6, 0),
        (9, 1),
    ]
    empty = r["slices"][1]
    assert empty["precision"] is empty["recall"] is empty["review_rate"] is None
    assert empty["confidence_95"]["recall"] is None
    stability = r["stability"]
    assert (stability["slices"], stability["empty_slices"]) == (4, 2)
    assert stability["slices_without_fraud"] == 1  # step 9: one legitimate payment
    # Recall is defined only in the window that had fraud; the empty and fraud-free ones
    # are left out of the spread rather than counted as 0.
    assert stability["recall"] == {
        "slices_defined": 1,
        "min": 1.0,
        "min_first_step": 0,
        "max": 1.0,
        "max_first_step": 0,
        "range": 0.0,
    }


def test_stability_spread_names_the_worst_and_best_windows() -> None:
    rows = [
        (1, 1, 1, 1.0),
        (1, 1, 1, 1.0),
        (2, 1, 0, 1.0),
        (2, 1, 1, 1.0),
        (3, 1, 0, 1.0),
    ]
    recall = time_slice_report(rows, slice_steps=1)["stability"]["recall"]
    assert (recall["min"], recall["min_first_step"]) == (0.0, 3)
    assert (recall["max"], recall["max_first_step"]) == (1.0, 1)
    assert recall["range"] == 1.0
    assert recall["slices_defined"] == 3


def test_empty_input_has_no_windows_and_null_spreads() -> None:
    r = time_slice_report([])
    assert r["slice_steps"] == DEFAULT_SLICE_STEPS == 24
    assert r["slices"] == []
    assert r["stability"]["precision"]["min"] is None
    assert r["stability"]["precision"]["slices_defined"] == 0


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "24"])
def test_slice_width_must_be_a_positive_integer(bad: object) -> None:
    with pytest.raises(ValueError, match="slice_steps"):
        time_slice_report([(1, 0, 0, 1.0)], slice_steps=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "rows",
    [[(-1, 0, 0, 1.0)], [(True, 0, 0, 1.0)], [(2, 0, 0, 1.0), (1, 0, 0, 1.0)]],
)
def test_steps_must_be_nonnegative_ints_in_order(rows: list[tuple[int, int, int, float]]) -> None:
    with pytest.raises(ValueError, match="step"):
        time_slice_report(rows)


def test_fixture_windows_partition_the_overall_report(tmp_path: Path) -> None:
    with InProcessService() as service:
        report = run(
            FIXTURE_PATH,
            tmp_path / "e.jsonl",
            "",
            None,
            KEY,
            None,
            CODE,
            service=service,
            slice_steps=3,
        )
    sliced = report["by_time_slice"]
    assert report["manifest"]["replay"]["slice_steps"] == 3
    assert [(s["first_step"], s["last_step"]) for s in sliced["slices"]] == [(1, 3), (4, 6)]
    for cell in report["confusion"]:
        assert sum(s["confusion"][cell] for s in sliced["slices"]) == report["confusion"][cell]
    assert sum(s["value"]["fraud_value_flagged"] for s in sliced["slices"]) == pytest.approx(
        report["value"]["fraud_value_flagged"]
    )
    # The fixture's policy catches every flagged fraud early and none late: the overall
    # precision of 0.75 is 1.0 in steps 1-3 and 0.0 in steps 4-6.
    assert [s["precision"] for s in sliced["slices"]] == [1.0, 0.0]
    assert sliced["stability"]["precision"]["range"] == 1.0


def test_golden_report_has_one_daily_window_matching_the_overall_counts() -> None:
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    sliced = golden["by_time_slice"]
    assert sliced["slice_steps"] == 24
    assert golden["manifest"]["replay"]["slice_steps"] == 24
    (only,) = sliced["slices"]  # the fixture spans steps 1-6, inside one simulated day
    assert only["confusion"] == golden["confusion"]
    assert only["value"] == golden["value"]


def test_bad_slice_width_fails_before_any_request(tmp_path: Path) -> None:
    class Untouchable(InProcessService):
        def get_rulebook(self):  # type: ignore[no-untyped-def]
            raise AssertionError("no request may be sent")

    with pytest.raises(ValueError, match="slice_steps"):
        run(
            FIXTURE_PATH,
            tmp_path / "e.jsonl",
            "",
            None,
            KEY,
            None,
            CODE,
            service=Untouchable(),
            slice_steps=0,
        )


def test_cli_rejects_a_nonpositive_slice_width(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "scripts/replay_paysim_preauth.py",
            "--in-process",
            "--slice-steps",
            "0",
            f"--output={tmp_path / 'e.jsonl'}",
            f"--report={tmp_path / 'r.json'}",
        ],
        cwd=ROOT,
        env={**os.environ, "FRE_REPLAY_HMAC_KEY": KEY.decode()},
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert result.returncode == 2
    assert "--slice-steps must be positive" in result.stderr
    assert not (tmp_path / "r.json").exists()
