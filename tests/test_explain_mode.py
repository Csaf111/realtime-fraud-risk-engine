"""FRE_EXPLAIN_MODE=flagged: same scores and decisions, explanations only when flagged."""

import pytest

from fraud_engine.config import Settings
from fraud_engine.features import FEATURE_NAMES
from fraud_engine.schemas import Decision
from fraud_engine.scoring import RiskEngine
from fraud_engine.trees import GradientBoostedTrees

from .conftest import fraud_txn, make_txn
from .test_trees import _repeat_feature_tree, _toy_tree


def _gbt() -> GradientBoostedTrees:
    return GradientBoostedTrees(
        feature_names=list(FEATURE_NAMES),
        base_score=-1.5,
        trees=[_toy_tree(), _repeat_feature_tree()],
        version="toy-gbt",
    )


class CountingModel:
    """Delegates to a real model and counts explain() calls."""

    def __init__(self, inner):
        self.inner = inner
        self.kind, self.version, self.metadata = inner.kind, inner.version, inner.metadata
        self.explain_calls = 0

    def predict_proba(self, features):
        return self.inner.predict_proba(features)

    def explain(self, features, top_k=5):
        self.explain_calls += 1
        return self.inner.explain(features, top_k)


@pytest.fixture(params=["lr", "gbt"])
def model(request, toy_model):
    return toy_model if request.param == "lr" else _gbt()


def test_default_is_all():
    assert Settings().explain_mode == "all"


def test_rejects_unknown_mode():
    with pytest.raises(ValueError, match="explain_mode"):
        Settings(explain_mode="sometimes")


@pytest.mark.parametrize(
    ("raw", "expected"), [(None, "all"), ("", "all"), (" Flagged ", "flagged")]
)
def test_from_env(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv("FRE_EXPLAIN_MODE", raising=False)
    else:
        monkeypatch.setenv("FRE_EXPLAIN_MODE", raw)
    assert Settings.from_env().explain_mode == expected


@pytest.mark.parametrize("txn", [make_txn(), fraud_txn()], ids=["benign", "fraud"])
def test_flagged_mode_never_changes_score_or_decision(model, txn):
    full = RiskEngine(Settings(), model=model).score(txn, update_state=False)
    lazy = RiskEngine(Settings(explain_mode="flagged"), model=model).score(txn, update_state=False)
    assert lazy.risk_score == full.risk_score
    assert lazy.model_score == full.model_score
    assert lazy.rules_score == full.rules_score
    assert lazy.decision == full.decision
    if full.decision == Decision.APPROVE:
        assert lazy.top_features == []
        assert not any(r.startswith("MODEL:") for r in lazy.reasons)
        assert lazy.reasons == [r for r in full.reasons if not r.startswith("MODEL:")]
    else:
        assert lazy.top_features == full.top_features
        assert lazy.reasons == full.reasons


def test_benign_and_fraud_cover_both_branches(model):
    eng = RiskEngine(Settings(), model=model)
    assert eng.score(make_txn(), update_state=False).decision == Decision.APPROVE
    assert eng.score(fraud_txn(), update_state=False).decision != Decision.APPROVE


def test_flagged_mode_skips_explain_only_for_approvals(model):
    counting = CountingModel(model)
    eng = RiskEngine(Settings(explain_mode="flagged"), model=counting)
    eng.score(make_txn(), update_state=False)
    assert counting.explain_calls == 0
    res = eng.score(fraud_txn(), update_state=False)
    assert counting.explain_calls == 1
    assert res.top_features


def test_all_mode_explains_every_transaction(model):
    counting = CountingModel(model)
    eng = RiskEngine(Settings(), model=counting)
    eng.score(make_txn(), update_state=False)
    eng.score(fraud_txn(), update_state=False)
    assert counting.explain_calls == 2


def test_review_threshold_counts_as_flagged(model):
    # A review-level decision (not only BLOCK) must still be explained.
    benign = make_txn()
    risk = RiskEngine(Settings(), model=model).score(benign, update_state=False).risk_score
    settings = Settings(explain_mode="flagged", review_threshold=risk, block_threshold=1.0)
    res = RiskEngine(settings, model=model).score(benign, update_state=False)
    assert res.decision == Decision.REVIEW
    assert (
        res.top_features
        == RiskEngine(Settings(), model=model).score(benign, update_state=False).top_features
    )


def test_rules_only_engine_unaffected():
    res = RiskEngine(Settings(explain_mode="flagged")).score(fraud_txn(), update_state=False)
    assert res.model_score is None and res.top_features == []
