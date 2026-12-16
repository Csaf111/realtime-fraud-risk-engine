"""The amount baseline, and the paired comparison written to the replay report (#77)."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from scripts.replay_paysim_preauth import FIXTURE_PATH, InProcessService, run
from sklearn.metrics import average_precision_score

from fraud_engine.baseline import AmountBaseline, compare_with_baseline, ranking_quality
from fraud_engine.config import Settings

ROOT = Path(__file__).resolve().parent.parent
KEY = b"fixture-only-pseudonymisation-key-not-a-secret"


def _replay(source: Path, tmp_path: Path, baseline: AmountBaseline | None = None) -> dict[str, Any]:
    with InProcessService() as service:
        return run(
            source,
            tmp_path / "events.jsonl",
            "",
            None,
            KEY,
            None,
            {"revision": None, "dirty": None},
            service=service,
            baseline=baseline,
        )


def _write_fixture(tmp_path: Path, change: dict[str, Any]) -> Path:
    """The fixture with each column in ``change`` rewritten by its function."""
    with FIXTURE_PATH.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    target = tmp_path / "changed.csv"
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, **{name: fn(row[name]) for name, fn in change.items()}})
    return target


def test_threshold_is_inclusive_and_matches_the_default_p002_setting() -> None:
    baseline = AmountBaseline()
    assert baseline.threshold == Settings().high_amount_threshold
    assert baseline.flags(200_000.0)
    assert not baseline.flags(199_999.99)


@pytest.mark.parametrize("threshold", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_threshold_is_rejected(threshold: float) -> None:
    with pytest.raises(ValueError, match="finite and positive"):
        AmountBaseline(threshold)


def test_comparison_counts_where_the_policies_disagree() -> None:
    report = compare_with_baseline(
        labels=[1, 1, 1, 1, 0, 0, 0],
        policy_flags=[True, True, False, False, True, False, False],
        policy_scores=[0.9, 0.8, 0.1, 0.0, 0.5, 0.2, 0.1],
        amounts=[500.0, 50.0, 100.0, 10.0, 20.0, 300.0, 5.0],
        baseline=AmountBaseline(100.0),
    )
    assert report["agreement"] == {
        "fraud": {
            "transactions": 4,
            "flagged_by_both": 1,
            "flagged_by_policy_only": 1,
            "flagged_by_baseline_only": 1,
            "flagged_by_neither": 1,
        },
        "legitimate": {
            "transactions": 3,
            "flagged_by_both": 0,
            "flagged_by_policy_only": 1,
            "flagged_by_baseline_only": 1,
            "flagged_by_neither": 1,
        },
    }
    assert report["baseline"]["confusion"] == {
        "true_positive": 2,
        "false_positive": 1,
        "false_negative": 2,
        "true_negative": 2,
    }
    assert report["baseline"]["flagged_count"] == 3


def test_average_precision_handles_ties_like_scikit_learn() -> None:
    labels = [1, 0, 1, 0, 0, 1]
    scores = [0.5, 0.5, 0.5, 0.2, 0.2, 0.2]
    assert ranking_quality(scores, labels) == pytest.approx(average_precision_score(labels, scores))


@pytest.mark.parametrize("labels", [[], [0, 0]])
def test_undefined_metrics_are_null_not_zero(labels: list[int]) -> None:
    n = len(labels)
    report = compare_with_baseline(
        labels=labels, policy_flags=[False] * n, policy_scores=[0.1] * n, amounts=[1.0] * n
    )
    assert report["baseline"]["precision"] is None
    assert report["baseline"]["recall"] is None
    assert report["average_precision"]["policy"] is None
    assert report["average_precision"]["baseline"] is None
    assert report["average_precision"]["fraud_count"] == 0


def test_misaligned_inputs_are_rejected() -> None:
    with pytest.raises(ValueError, match="same length"):
        compare_with_baseline(labels=[1], policy_flags=[], policy_scores=[0.1], amounts=[1.0])


def test_replay_comparison_is_consistent_with_the_policy_report(tmp_path: Path) -> None:
    report = _replay(FIXTURE_PATH, tmp_path)
    comparison = report["baseline_comparison"]
    fraud, legit = comparison["agreement"]["fraud"], comparison["agreement"]["legitimate"]
    both, policy_only = "flagged_by_both", "flagged_by_policy_only"
    assert fraud[both] + fraud[policy_only] == report["confusion"]["true_positive"]
    assert legit[both] + legit[policy_only] == report["confusion"]["false_positive"]
    assert fraud["transactions"] + legit["transactions"] == report["transactions"]
    assert comparison["average_precision"]["policy"] == report["average_precision"]
    # The fixture must show a disagreement in each direction, or the section proves nothing.
    assert fraud[policy_only] > 0
    assert legit["flagged_by_baseline_only"] > 0


def test_average_precision_is_reported_per_type_and_null_without_fraud(tmp_path: Path) -> None:
    by_type = _replay(FIXTURE_PATH, tmp_path)["by_transaction_type"]
    for group in by_type.values():
        fraud = group["confusion"]["true_positive"] + group["confusion"]["false_negative"]
        assert (group["average_precision"] is None) == (fraud == 0)


def test_labels_and_post_event_columns_never_change_what_either_policy_flags(
    tmp_path: Path,
) -> None:
    """Flip every label and rewrite the columns unknown at decision time: the workload of
    both policies must not move."""
    changed = _write_fixture(
        tmp_path,
        {
            "isFraud": lambda value: str(1 - int(value)),
            "isFlaggedFraud": lambda value: str(1 - int(value)),
            "newbalanceOrig": lambda value: "123456.0",
            "newbalanceDest": lambda value: "654321.0",
        },
    )
    before, after = _replay(FIXTURE_PATH, tmp_path), _replay(changed, tmp_path)
    assert before["flagged_count"] == after["flagged_count"]
    old, new = before["baseline_comparison"], after["baseline_comparison"]
    assert old["baseline"]["flagged_count"] == new["baseline"]["flagged_count"]
    # With labels flipped, the fraud and legitimate splits swap places exactly.
    assert old["agreement"]["fraud"] == new["agreement"]["legitimate"]
    assert old["agreement"]["legitimate"] == new["agreement"]["fraud"]


def test_baseline_threshold_changes_only_the_baseline(tmp_path: Path) -> None:
    default = _replay(FIXTURE_PATH, tmp_path)
    low = _replay(FIXTURE_PATH, tmp_path, AmountBaseline(1_000.0))
    assert low["baseline_comparison"]["baseline"]["amount_threshold"] == 1_000.0
    flagged = [r["baseline_comparison"]["baseline"]["flagged_count"] for r in (default, low)]
    assert flagged[1] > flagged[0]
    default.pop("baseline_comparison")
    low.pop("baseline_comparison")
    assert default == low


def _cli(tmp_path: Path, amount: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "scripts/replay_paysim_preauth.py",
            "--in-process",
            f"--baseline-amount={amount}",
            f"--output={tmp_path / 'events.jsonl'}",
            f"--report={tmp_path / 'report.json'}",
        ],
        cwd=ROOT,
        env={**os.environ, "FRE_REPLAY_HMAC_KEY": KEY.decode()},
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )


def test_cli_records_the_chosen_threshold_and_rejects_an_invalid_one(tmp_path: Path) -> None:
    rejected = _cli(tmp_path, "-5")
    assert rejected.returncode == 2
    assert "finite and positive" in rejected.stderr
    assert not (tmp_path / "report.json").exists()
    accepted = _cli(tmp_path, "5000")
    assert accepted.returncode == 0, accepted.stderr
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["baseline_comparison"]["baseline"]["amount_threshold"] == 5000.0
