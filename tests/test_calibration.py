import json
import math

import numpy as np
import pytest
from sklearn.metrics import brier_score_loss

from fraud_engine.calibration import calibration_report, summary_line
from fraud_engine.synthetic import write_csv
from fraud_engine.train import train


def test_perfectly_calibrated_bins_have_zero_ece():
    # Bin [0.2, 0.3): five rows at 0.2, one fraud -> rate 0.2. Bin [0.8, 0.9]: rate 0.8.
    labels = [1, 0, 0, 0, 0, 1, 1, 1, 1, 0]
    scores = [0.2] * 5 + [0.8] * 5
    rep = calibration_report(labels, scores)
    assert rep["ece"] == pytest.approx(0.0)
    assert rep["mce"] == pytest.approx(0.0)
    assert rep["n"] == 10 and rep["positives"] == 5
    assert rep["prevalence"] == pytest.approx(0.5)
    assert rep["mean_score"] == pytest.approx(0.5)
    filled = [b for b in rep["bins"] if b["count"]]
    assert [(b["lower"], b["count"]) for b in filled] == [(0.2, 5), (0.8, 5)]


def test_overconfident_scores_show_a_calibration_gap():
    # Class-balanced training inflates scores: everything near 0.9, 10% fraud.
    labels = [1] + [0] * 9
    scores = [0.9] * 10
    rep = calibration_report(labels, scores)
    assert rep["ece"] == pytest.approx(0.8)
    assert rep["mce"] == pytest.approx(0.8)
    assert rep["brier_skill"] < 0  # worse than always predicting the prevalence


def test_brier_matches_sklearn_and_skill_against_prevalence():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, size=500).tolist()
    scores = rng.random(500).tolist()
    rep = calibration_report(labels, scores)
    assert rep["brier"] == pytest.approx(brier_score_loss(labels, scores))
    prev = sum(labels) / len(labels)
    assert rep["brier_reference"] == pytest.approx(prev * (1 - prev))
    assert rep["brier_skill"] == pytest.approx(1 - rep["brier"] / rep["brier_reference"])


def test_bins_cover_unit_interval_and_counts_sum():
    labels = [0, 1, 0, 1, 0]
    scores = [0.0, 0.1, 0.5, 0.99, 1.0]  # 1.0 lands in the last (closed) bin
    rep = calibration_report(labels, scores, n_bins=4)
    assert rep["n_bins"] == 4
    assert [b["count"] for b in rep["bins"]] == [2, 0, 1, 2]
    assert rep["bins"][1]["mean_score"] is None and rep["bins"][1]["fraud_rate"] is None
    assert rep["bins"][0]["lower"] == 0.0 and rep["bins"][-1]["upper"] == 1.0
    assert sum(b["count"] for b in rep["bins"]) == rep["n"]


def test_single_class_window_has_undefined_skill():
    rep = calibration_report([0, 0, 0], [0.1, 0.0, 0.2])
    assert rep["brier_reference"] == 0.0
    assert rep["brier_skill"] is None
    assert "skill=n/a" in summary_line(rep)
    json.dumps(rep)  # None serialises as null, not NaN


def test_accepts_numpy_scalars():
    rep = calibration_report(np.array([0, 1]), np.array([0.25, 0.75]))
    assert rep["brier"] == pytest.approx(0.0625)


@pytest.mark.parametrize(
    ("labels", "scores", "n_bins"),
    [
        ([], [], 10),
        ([0, 1], [0.5], 10),
        ([0], [1.5], 10),
        ([0], [-0.1], 10),
        ([0], [math.nan], 10),
        ([0], [True], 10),
        ([0], ["0.5"], 10),
        ([2], [0.5], 10),
        ([True], [0.5], 10),
        ([0], [0.5], 0),
        ([0], [0.5], True),
    ],
)
def test_rejects_invalid_input(labels, scores, n_bins):
    with pytest.raises(ValueError):
        calibration_report(labels, scores, n_bins=n_bins)


def test_summary_line_reports_key_numbers():
    rep = calibration_report([1, 0], [0.75, 0.25])
    line = summary_line(rep)
    assert "Brier=0.0625" in line and "ECE=0.2500" in line and "skill=0.750" in line


@pytest.mark.slow
def test_training_writes_calibration_for_the_test_window(tmp_path):
    data = write_csv(tmp_path / "s.csv", n=3000, fraud_rate=0.03)
    out = tmp_path / "model.json"
    metrics = train(data, out, gap_steps=5, version="cal")
    cal = metrics["calibration"]
    on_disk = json.loads(out.with_suffix(".metrics.json").read_text())["calibration"]
    assert on_disk == cal
    assert cal["n"] == metrics["split"]["test_rows"]
    assert 0.0 <= cal["brier"] <= 1.0 and 0.0 <= cal["ece"] <= 1.0
