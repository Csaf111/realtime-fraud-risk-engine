"""Value-weighted and per-transaction-type outcomes in the training report.

The PaySim replay report already gives money at stake and a per-type breakdown; these tests
pin the same contract for the training evaluator, and that the raw columns it needs are
carried for evaluation only and can never be used as model features.
"""

from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from fraud_engine.evaluation import outcome_report, value_report
from fraud_engine.features import FEATURE_NAMES
from fraud_engine.preprocessing import (
    EVAL_COLUMNS,
    LeakageError,
    build_feature_frame,
    leakage_checks,
    load_paysim,
    temporal_split,
)
from fraud_engine.synthetic import write_csv
from fraud_engine.train import _metrics, train

Y = np.array([1, 0, 1, 0, 0, 1])
P = np.array([0.9, 0.8, 0.2, 0.1, 0.6, 0.7])
AMOUNTS = np.array([100.0, 50.5, 2000.0, 10.0, 0.1, 0.2])
TYPES = np.array(["TRANSFER", "TRANSFER", "CASH_OUT", "PAYMENT", "CASH_OUT", "CASH_OUT"])


def test_metrics_without_amounts_or_types_keep_their_shape():
    report = _metrics(Y, P, 0.5)
    assert "value" not in report and "by_transaction_type" not in report


def test_value_matches_value_report_at_the_same_threshold():
    report = _metrics(Y, P, 0.5, amounts=AMOUNTS)
    flagged = (P >= 0.5).tolist()
    assert report["value"] == value_report(zip(Y.tolist(), flagged, AMOUNTS.tolist(), strict=True))
    # Hand check: frauds 100 + 2000 + 0.2, flagged 100 + 0.2; legit flagged 50.5 + 0.1.
    assert report["value"]["fraud_value_flagged"] == pytest.approx(100.2)
    assert report["value"]["fraud_value_missed"] == pytest.approx(2000.0)
    assert report["value"]["legitimate_value_flagged"] == pytest.approx(50.6)


def test_by_type_partitions_the_test_window():
    report = _metrics(Y, P, 0.5, amounts=AMOUNTS, types=TYPES)
    by_type = report["by_transaction_type"]
    assert list(by_type) == ["CASH_OUT", "PAYMENT", "TRANSFER"]  # sorted, stable JSON
    assert sum(t["transactions"] for t in by_type.values()) == report["transactions"]
    for key in ("true_positive", "false_positive", "false_negative", "true_negative"):
        total = sum(t["confusion"][key] for t in by_type.values())
        assert total == report["confusion"][key]
    fraud_value = sum(Decimal(repr(t["value"]["fraud_value"])) for t in by_type.values())
    assert float(fraud_value) == report["value"]["fraud_value"]
    # Types do not nest further.
    assert all("by_transaction_type" not in t for t in by_type.values())


def test_by_type_reports_undefined_metrics_as_null():
    by_type = _metrics(Y, P, 0.5, amounts=AMOUNTS, types=TYPES)["by_transaction_type"]
    payment = by_type["PAYMENT"]  # one legitimate payment, not flagged
    assert payment["roc_auc"] is None and payment["pr_auc"] is None
    assert payment["precision"] is None and payment["recall"] is None
    assert payment["value"]["value_recall"] is None
    assert payment["confidence_95"]["precision"] is None
    cash_out = by_type["CASH_OUT"]
    assert cash_out == {
        **cash_out,
        **outcome_report([(1, False), (0, True), (1, True)]),
    }


def test_by_type_without_amounts_has_no_value():
    by_type = _metrics(Y, P, 0.5, types=TYPES)["by_transaction_type"]
    assert all("value" not in t for t in by_type.values())


@pytest.mark.parametrize("field", ["amounts", "types"])
def test_misaligned_evaluation_columns_are_rejected(field):
    short = {"amounts": AMOUNTS[:-1], "types": TYPES[:-1]}[field]
    with pytest.raises(ValueError, match="one entry per scored transaction"):
        _metrics(Y, P, 0.5, **{field: short})


@pytest.fixture(scope="module")
def frame(tmp_path_factory):
    path = write_csv(tmp_path_factory.mktemp("d") / "s.csv", n=1500, fraud_rate=0.04)
    return load_paysim(path), build_feature_frame(load_paysim(path))


def test_frame_carries_raw_amount_and_type_after_the_features(frame):
    raw, feats = frame
    assert list(feats.columns[: len(FEATURE_NAMES)]) == list(FEATURE_NAMES)
    assert set(EVAL_COLUMNS) <= set(feats.columns)
    ordered = raw.sort_values("step", kind="mergesort").reset_index(drop=True)
    assert feats["amount"].tolist() == ordered["amount"].astype(float).tolist()
    assert feats["type"].tolist() == ordered["type"].astype(str).tolist()


def test_features_do_not_depend_on_the_evaluation_columns(frame):
    """Changing the copied-through amount after the fact cannot move a feature."""
    _, feats = frame
    before = feats[list(FEATURE_NAMES)].copy()
    feats = feats.assign(amount=0.0, type="X")
    pd.testing.assert_frame_equal(before, feats[list(FEATURE_NAMES)])


@pytest.mark.parametrize("column", EVAL_COLUMNS)
def test_leakage_checks_refuse_evaluation_columns_as_features(frame, column):
    _, feats = frame
    tr, te, _ = temporal_split(feats, test_frac=0.2, gap_steps=2)
    with pytest.raises(LeakageError, match=column):
        leakage_checks(tr, te, [*FEATURE_NAMES, column], gap_steps=2)


@pytest.mark.slow
def test_train_reports_value_and_types_for_model_and_rules(tmp_path):
    data = write_csv(tmp_path / "s.csv", n=4000, fraud_rate=0.03)
    metrics = train(data, tmp_path / "m.json", gap_steps=5, version="t")
    test_rows = metrics["split"]["test_rows"]
    for name in ("model", "rules_only_baseline"):
        report = metrics[name]
        assert report["value"]["fraud_count"] + report["value"]["legitimate_count"] == test_rows
        assert report["value"]["fraud_count"] == (
            report["confusion"]["true_positive"] + report["confusion"]["false_negative"]
        )
        assert sum(t["transactions"] for t in report["by_transaction_type"].values()) == test_rows
