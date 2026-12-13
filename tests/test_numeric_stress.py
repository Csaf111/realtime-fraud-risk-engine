"""Numerical stress: schema-valid extremes never yield non-finite features, scores or 500s.

Amounts and balances are validated as finite and non-negative, but sums of two values near
``sys.float_info.max`` still overflow to ``inf`` in IEEE-754 arithmetic. Before saturation,
one request with near-max balances (or a velocity window holding a few near-max amounts)
made the model path raise, so that account or destination got HTTP 500 for the whole window.
"""

from __future__ import annotations

import itertools
import math
import sys
from typing import Any

import pytest
from fastapi.testclient import TestClient

from fraud_engine.api import create_app
from fraud_engine.config import Settings
from fraud_engine.features import (
    FEATURE_NAMES,
    compute_features,
    dest_balance_error,
    orig_balance_error,
    saturate,
)
from fraud_engine.model import LogisticBaseline
from fraud_engine.preauth import compute_preauth_features
from fraud_engine.scoring import RiskEngine
from fraud_engine.state import VelocitySnapshot
from fraud_engine.trees import GradientBoostedTrees, RegressionTree

from .conftest import fraud_txn, make_txn

BIG = sys.float_info.max
TYPES = ("CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER")
EXTREMES = (0.0, 1.0, BIG)
N = len(FEATURE_NAMES)


def _finite(values: dict[str, float]) -> bool:
    return all(math.isfinite(v) for v in values.values())


# ---- saturate ---------------------------------------------------------------------------
def test_saturate_clamps_infinities_and_keeps_everything_else():
    assert saturate(math.inf) == BIG
    assert saturate(-math.inf) == -BIG
    for value in (0.0, -0.0, 1.5, -1e300, BIG, -BIG, 5e-324):
        assert saturate(value) == value
    assert math.isnan(saturate(math.nan))  # left for the model's own finiteness check


def test_balance_errors_saturate_instead_of_overflowing():
    cash_in = make_txn(type="CASH_IN", amount=BIG, oldbalanceOrg=BIG, newbalanceOrig=0.0)
    assert orig_balance_error(cash_in) == BIG
    debit = make_txn(type="TRANSFER", amount=BIG, oldbalanceOrg=0.0, newbalanceOrig=BIG)
    assert orig_balance_error(debit) == -BIG
    dest = make_txn(amount=BIG, oldbalanceDest=BIG, newbalanceDest=0.0)
    assert dest_balance_error(dest) == BIG


# ---- feature contract -------------------------------------------------------------------
@pytest.mark.parametrize("txn_type", TYPES)
def test_every_schema_valid_extreme_yields_finite_features(txn_type):
    velocities = (
        VelocitySnapshot(),
        VelocitySnapshot(3, BIG, 2, BIG),
        VelocitySnapshot(3, math.inf, 2, math.inf),  # a window of several near-max amounts
    )
    for amount, old_o, new_o, old_d, new_d in itertools.product(EXTREMES, repeat=5):
        txn = make_txn(
            type=txn_type,
            amount=amount,
            oldbalanceOrg=old_o,
            newbalanceOrig=new_o,
            oldbalanceDest=old_d,
            newbalanceDest=new_d,
        )
        for velocity in velocities:
            features = compute_features(txn, velocity)
            assert tuple(features) == FEATURE_NAMES
            assert _finite(features), (txn, velocity, features)


def test_saturation_leaves_ordinary_features_unchanged():
    """Bit-for-bit parity with the unsaturated formulas wherever nothing overflowed."""
    velocity = VelocitySnapshot(2, 1_234.5, 1, 99.0)
    for txn in (make_txn(), fraud_txn(), make_txn(type="CASH_IN", amount=50.0)):
        features = compute_features(txn, velocity)
        assert features["log_orig_amount_window"] == math.log1p(1_234.5)
        assert features["log_dest_inbound_window"] == math.log1p(99.0)
        raw = txn["oldbalanceDest"] + txn["amount"] - txn["newbalanceDest"]
        assert features["dest_balance_error"] == math.copysign(math.log1p(abs(raw)), raw)


def test_preauth_features_stay_finite_with_overflowed_velocity_sums():
    txn = {"step": 3, "type": "TRANSFER", "amount": BIG, "available_balance": BIG, "nameDest": "C9"}
    features = compute_preauth_features(txn, VelocitySnapshot(4, math.inf, 4, math.inf))
    assert _finite(features)
    assert features["log_orig_amount_window"] == math.log1p(BIG)


# ---- model guards -----------------------------------------------------------------------
def _lr(coef: list[float], scale: float = 1.0, mean: float = 0.0) -> LogisticBaseline:
    return LogisticBaseline(
        feature_names=list(FEATURE_NAMES),
        mean=[mean] * N,
        scale=[scale] * N,
        coef=coef,
        intercept=0.0,
    )


def test_lr_rejects_artifacts_whose_per_unit_weight_overflows():
    with pytest.raises(ValueError, match="coef/scale or mean/scale overflows"):
        _lr([1e300] * N, scale=1e-300)
    with pytest.raises(ValueError, match="coef/scale or mean/scale overflows"):
        _lr([0.0] * N, scale=1e-300, mean=1e300)


def test_lr_contribution_or_log_odds_overflow_fails_closed():
    features = compute_features(make_txn(amount=BIG, oldbalanceOrg=BIG))  # log_amount ~ 710
    coef = [0.0] * N
    coef[FEATURE_NAMES.index("log_amount")] = 1e306
    with pytest.raises(ValueError, match="contributions overflowed"):
        _lr(coef).predict_proba(features)
    coef = [0.0] * N
    coef[FEATURE_NAMES.index("type_PAYMENT")] = 1.5e308  # finite on its own...
    coef[FEATURE_NAMES.index("dest_is_merchant")] = 1.5e308  # ...but the sum overflows
    with pytest.raises(ValueError, match="log-odds overflowed"):
        _lr(coef).explain(compute_features(make_txn()))


def _stump(leaf: float) -> RegressionTree:
    return RegressionTree(
        feature=[0, -1, -1],
        threshold=[1.0, 0.0, 0.0],
        left=[1, -1, -1],
        right=[2, -1, -1],
        value=[0.0, -leaf, leaf],
        cover=[2.0, 1.0, 1.0],
    )


def test_gbt_rejects_leaves_that_can_overflow_the_margin():
    with pytest.raises(ValueError, match="overflow the log-odds"):
        GradientBoostedTrees(list(FEATURE_NAMES), 0.0, [_stump(1e308), _stump(1e308)])
    ok = GradientBoostedTrees(list(FEATURE_NAMES), 0.0, [_stump(1e307), _stump(1e307)])
    assert math.isfinite(ok.log_odds(compute_features(make_txn(amount=BIG))))


# ---- end to end through the API ---------------------------------------------------------
def _dense_lr() -> LogisticBaseline:
    """Every feature carries weight, so any non-finite feature would surface."""
    return _lr([0.01] * N)


def _toy_gbt() -> GradientBoostedTrees:
    return GradientBoostedTrees(list(FEATURE_NAMES), -1.0, [_stump(0.5)], version="stress-gbt")


def _extreme(i: int, **overrides: Any) -> dict[str, Any]:
    txn = make_txn(
        transaction_id=f"stress-{i}",
        type="CASH_IN" if i % 2 else "TRANSFER",
        amount=BIG,
        nameOrig="C-poisoned",
        oldbalanceOrg=BIG,
        newbalanceOrig=0.0,
        nameDest="C-mule",
        oldbalanceDest=BIG,
        newbalanceDest=0.0,
    )
    txn.update(overrides)
    return txn


@pytest.mark.parametrize("model", [_dense_lr(), _toy_gbt()], ids=["lr", "gbt"])
def test_v1_scores_near_max_values_and_poisoned_windows_without_500(model):
    settings = Settings(explain_mode="all")
    app = create_app(settings, engine=RiskEngine(settings, model=model))
    with TestClient(app, raise_server_exceptions=False) as client:
        # Repeats on one account and one destination push the window sums past float max.
        for i in range(4):
            response = client.post("/v1/score", json=_extreme(i))
            assert response.status_code == 200, response.text
            body = response.json()
            assert 0.0 <= body["risk_score"] <= 1.0
            assert math.isfinite(body["model_score"])
            assert all(math.isfinite(c["contribution"]) for c in body["top_features"])
        # An ordinary payment to the same destination still scores.
        normal = make_txn(transaction_id="after", nameDest="C-mule")
        assert client.post("/v1/score", json=normal).status_code == 200
        assert client.get("/metrics").status_code == 200


def test_v2_scores_near_max_values_and_poisoned_windows_without_500():
    with TestClient(create_app(Settings()), raise_server_exceptions=False) as client:
        for i in range(4):
            payload = {
                "transaction_id": f"v2-stress-{i}",
                "step": 10,
                "type": "TRANSFER",
                "amount": BIG,
                "nameOrig": "C-poisoned",
                "available_balance": BIG,
                "nameDest": "C-mule",
            }
            response = client.post("/v2/score", json=payload)
            assert response.status_code == 200, response.text
            assert 0.0 <= response.json()["risk_score"] <= 1.0
