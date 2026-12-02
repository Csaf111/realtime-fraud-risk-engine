"""API, contract and idempotency tests for the pre-authorisation v2 scorer."""

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from fraud_engine.api import create_app
from fraud_engine.config import Settings
from fraud_engine.preauth_rules import PreAuthTransaction, preauth_rulebook, score_preauth
from fraud_engine.schemas import Decision
from fraud_engine.state import VelocitySnapshot


def transaction(**overrides):
    data = {
        "transaction_id": "preauth-1",
        "step": 10,
        "type": "TRANSFER",
        "amount": 100.0,
        "nameOrig": "C1",
        "available_balance": 1_000.0,
        "nameDest": "C2",
    }
    data.update(overrides)
    return data


@pytest.mark.parametrize(
    "field,value",
    [
        ("oldbalanceOrg", 1_000),
        ("newbalanceOrig", 900),
        ("oldbalanceDest", 0),
        ("newbalanceDest", 100),
        ("isFraud", 1),
        ("isFlaggedFraud", 0),
    ],
)
def test_contract_rejects_payments_post_event_fields_and_labels(field, value):
    with pytest.raises(ValidationError):
        PreAuthTransaction.model_validate({**transaction(), field: value})


@pytest.mark.parametrize("amount", [-1, float("nan"), float("inf"), float("-inf")])
def test_contract_rejects_invalid_amount(amount):
    with pytest.raises(ValidationError):
        PreAuthTransaction.model_validate(transaction(amount=amount))


@pytest.mark.parametrize("balance", [-1, float("nan"), float("inf"), float("-inf")])
def test_contract_rejects_invalid_available_balance(balance):
    with pytest.raises(ValidationError):
        PreAuthTransaction.model_validate(transaction(available_balance=balance))


def test_rule_score_is_deterministic_and_explainable():
    txn = PreAuthTransaction.model_validate(transaction(amount=1_000, available_balance=1_000))
    first = score_preauth(txn, VelocitySnapshot(), review_threshold=0.3)
    second = score_preauth(txn, VelocitySnapshot(), review_threshold=0.3)
    assert first.risk_score == second.risk_score == 0.35
    assert first.decision == Decision.REVIEW
    assert [hit.code for hit in first.rule_hits] == ["P001", "P004"]
    assert first.model_score is None
    assert first.model_version == "preauth-rules-v2.1"


def test_rulebook_matches_stable_reason_codes():
    assert [rule["code"] for rule in preauth_rulebook()] == [
        "P001", "P002", "P003", "P004", "P005", "P006"
    ]


def test_prior_velocity_only():
    txn = PreAuthTransaction.model_validate(transaction())
    base = score_preauth(txn, VelocitySnapshot())
    frequent = score_preauth(txn, VelocitySnapshot(orig_txn_count=4))
    assert frequent.risk_score > base.risk_score
    assert "P005" in [hit.code for hit in frequent.rule_hits]


def test_v2_endpoint_rejects_post_event_fields_and_scores_valid_payload():
    with TestClient(create_app()) as client:
        response = client.post("/v2/score", json=transaction())
        assert response.status_code == 200
        assert response.json()["model_version"] == "preauth-rules-v2.1"
        assert response.json()["model_score"] is None

        rejected = client.post("/v2/score", json={**transaction(), "newbalanceOrig": 0})
        assert rejected.status_code == 422


def test_v2_idempotency_replays_without_recording_velocity_again():
    app = create_app(Settings())
    with TestClient(app) as client:
        payload = transaction()
        first = client.post("/v2/score", json=payload)
        retry = client.post("/v2/score", json=payload)
        assert first.status_code == retry.status_code == 200
        assert "x-idempotent-replay" not in first.headers
        assert retry.headers["x-idempotent-replay"] == "true"
        assert retry.json() == first.json()

        snapshot = app.state.engine.store.snapshot("v2:C1", "v2:C2", 10)
        assert snapshot.orig_txn_count == 1

        conflict = client.post("/v2/score", json={**payload, "amount": 101})
        assert conflict.status_code == 409
        assert "different payload" in conflict.json()["detail"]
        metrics = client.get("/metrics").text
        assert 'fre_requests_total{endpoint="score_v2"} 3' in metrics
        assert "fre_idempotent_replays_total 1" in metrics
        assert "fre_idempotency_conflicts_total 1" in metrics


def test_v1_and_v2_idempotency_and_velocity_are_isolated():
    app = create_app(Settings())
    with TestClient(app) as client:
        legacy = {
            "transaction_id": "same-id",
            "step": 10,
            "type": "TRANSFER",
            "amount": 100.0,
            "nameOrig": "C1",
            "oldbalanceOrg": 1_000.0,
            "newbalanceOrig": 900.0,
            "nameDest": "C2",
            "oldbalanceDest": 0.0,
            "newbalanceDest": 100.0,
        }
        preauth = transaction(transaction_id="same-id")
        assert client.post("/v1/score", json=legacy).status_code == 200
        assert client.post("/v2/score", json=preauth).status_code == 200
        assert app.state.engine.store.snapshot("C1", "C2", 10).orig_txn_count == 1
        assert app.state.engine.store.snapshot("v2:C1", "v2:C2", 10).orig_txn_count == 1


def test_v2_uses_scoring_keys_not_label_only_keys():
    score_key = "score-key-0123456789abcdef"
    label_key = "label-key-0123456789abcdef"
    app = create_app(Settings(api_keys=(score_key,), label_api_keys=(label_key,)))
    with TestClient(app) as client:
        assert client.post("/v2/score", json=transaction()).status_code == 401
        assert client.post(
            "/v2/score", json=transaction(), headers={"x-api-key": label_key}
        ).status_code == 401
        assert client.post(
            "/v2/score", json=transaction(), headers={"x-api-key": score_key}
        ).status_code == 200


def test_v2_results_do_not_enter_v1_decision_metrics():
    app = create_app(Settings())
    with TestClient(app) as client:
        assert client.post("/v2/score", json=transaction()).status_code == 200
        metrics = client.get("/metrics").text
        assert "fre_scored_total 0" in metrics
        assert 'fre_requests_total{endpoint="score_v2"} 1' in metrics
        assert 'fre_http_responses_total{route="/v2/score",status="200"} 1' in metrics


def test_v2_rulebook_endpoint():
    with TestClient(create_app()) as test_client:
        response = test_client.get("/v2/rules")
        assert response.status_code == 200
        assert [rule["code"] for rule in response.json()] == [
            "P001", "P002", "P003", "P004", "P005", "P006"
        ]


def test_high_value_overspend_and_depletion_rules():
    txn = PreAuthTransaction.model_validate(
        transaction(amount=250_001, available_balance=100)
    )
    result = score_preauth(
        txn,
        VelocitySnapshot(),
        review_threshold=0.3,
        block_threshold=0.7,
        high_amount_threshold=200_000,
    )
    assert {hit.code for hit in result.rule_hits} >= {"P001", "P002", "P003", "P004"}
    assert result.decision == Decision.BLOCK


def test_cash_in_is_not_treated_as_a_debit():
    txn = PreAuthTransaction.model_validate(
        transaction(type="CASH_IN", amount=1_000, available_balance=0)
    )
    result = score_preauth(txn, VelocitySnapshot())
    assert "P003" not in {hit.code for hit in result.rule_hits}
    assert "P004" not in {hit.code for hit in result.rule_hits}


def test_destination_velocity_uses_prior_inbound_events():
    txn = PreAuthTransaction.model_validate(transaction(type="PAYMENT"))
    result = score_preauth(txn, VelocitySnapshot(dest_inbound_count=5))
    assert "P006" in {hit.code for hit in result.rule_hits}


def test_invalid_scoring_thresholds_are_rejected():
    txn = PreAuthTransaction.model_validate(transaction())
    with pytest.raises(ValueError, match="thresholds"):
        score_preauth(txn, VelocitySnapshot(), review_threshold=0.9, block_threshold=0.8)
    with pytest.raises(ValueError, match="high_amount_threshold"):
        score_preauth(txn, VelocitySnapshot(), high_amount_threshold=float("nan"))


def test_missing_transaction_id_and_disabled_cache_bypass_replay():
    payload = transaction()
    payload.pop("transaction_id")
    app = create_app(Settings())
    with TestClient(app) as client:
        first = client.post("/v2/score", json=payload)
        second = client.post("/v2/score", json=payload)
        assert first.status_code == second.status_code == 200
        assert "x-idempotent-replay" not in second.headers
        assert app.state.engine.store.snapshot("v2:C1", "v2:C2", 10).orig_txn_count == 2

    app = create_app(Settings(idempotency_capacity=0))
    with TestClient(app) as client:
        payload["transaction_id"] = "no-cache"
        first = client.post("/v2/score", json=payload)
        second = client.post("/v2/score", json=payload)
        assert first.status_code == second.status_code == 200
        assert "x-idempotent-replay" not in second.headers


def test_contract_rejects_empty_transaction_id():
    with pytest.raises(ValidationError):
        PreAuthTransaction.model_validate(transaction(transaction_id=""))
