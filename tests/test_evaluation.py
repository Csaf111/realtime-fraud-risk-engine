"""Shared evaluation reporting: counts beside every rate, undefined rates are null."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from scripts.replay_paysim_preauth import evaluate
from sklearn.metrics import precision_score, recall_score

from fraud_engine.evaluation import outcome_report, ratio
from fraud_engine.train import _metrics


def test_ratio_is_undefined_not_zero_for_an_empty_denominator():
    assert ratio(0, 0) is None
    assert ratio(0, 4) == 0.0
    assert ratio(1, 4) == 0.25


def test_outcome_report_counts_back_every_rate():
    r = outcome_report([(1, 1), (1, 1), (0, 1), (1, 0), (0, 0), (0, 0), (0, 0), (0, 0)])
    assert r["confusion"] == {
        "true_positive": 2,
        "false_positive": 1,
        "false_negative": 1,
        "true_negative": 4,
    }
    assert (r["transactions"], r["flagged_count"]) == (8, 3)
    assert r["fraud_prevalence"] == r["review_rate"] == 3 / 8
    assert r["precision"] == r["recall"] == 2 / 3


@pytest.mark.parametrize(
    ("outcomes", "precision", "recall"),
    [
        ([(1, 0), (0, 0)], None, 0.0),  # fraud missed, nothing flagged
        ([(0, 1), (0, 0)], 0.0, None),  # only false alarms, no fraud to find
        ([(0, 0)], None, None),
        ([], None, None),
    ],
)
def test_undefined_is_distinguished_from_zero(outcomes, precision, recall):
    r = outcome_report(outcomes)
    assert r["precision"] == precision
    assert r["recall"] == recall


def test_empty_sample_has_no_prevalence_or_review_rate():
    # A header-only replay input used to report 0% fraud and a 0% review rate.
    report = evaluate([])
    assert report["transactions"] == 0
    assert report["fraud_prevalence"] is None
    assert report["review_rate"] is None


def test_training_metrics_match_scikit_learn_where_defined():
    rng = np.random.default_rng(3)
    y = (rng.random(500) < 0.1).astype(int)
    p = np.clip(rng.random(500) * 0.7 + 0.3 * y, 0, 1)
    m = _metrics(y, p, 0.5)
    pred = (p >= 0.5).astype(int)
    assert m["precision"] == pytest.approx(precision_score(y, pred))
    assert m["recall"] == pytest.approx(recall_score(y, pred))
    assert m["transactions"] == 500
    assert m["confusion"]["true_positive"] + m["confusion"]["false_negative"] == y.sum()
    assert all(type(v) is int for v in m["confusion"].values())


@pytest.mark.filterwarnings("error")  # scikit-learn warns when asked for an undefined metric
@pytest.mark.parametrize("label", [0, 1])
def test_single_class_training_metrics_are_null_and_valid_json(label):
    m = _metrics(np.full(3, label), np.array([0.1, 0.2, 0.3]), 0.5)
    assert m["roc_auc"] is None
    assert m["precision"] is None  # nothing reaches the threshold
    if label:
        assert m["recall"] == 0.0
        assert math.isclose(m["pr_auc"], 1.0)
    else:
        assert m["recall"] is None
        assert m["pr_auc"] is None
    json.dumps(m, allow_nan=False)
