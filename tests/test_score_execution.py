"""FRE_SCORE_EXECUTION: inline (event-loop) vs threadpool scoring for POST /v1/score."""

from __future__ import annotations

import asyncio
import threading
import time

import fakeredis
import pytest
from fastapi.testclient import TestClient

from fraud_engine.api import create_app
from fraud_engine.config import Settings
from fraud_engine.execution import ScoreExecution, resolve_score_execution
from fraud_engine.idempotency import (
    ClaimInFlightError,
    IdempotencyCache,
    IdempotencyConflictError,
    LookupStatus,
    fingerprint,
)
from fraud_engine.schemas import Transaction
from fraud_engine.scoring import RiskEngine
from fraud_engine.state import VelocityStore
from fraud_engine.state_redis import RedisVelocityStore

from .conftest import fraud_txn, make_txn
from .test_idempotency import _result


def _redis_store() -> RedisVelocityStore:
    return RedisVelocityStore(fakeredis.FakeRedis(server=fakeredis.FakeServer()))


def _on_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


class LoopProbeEngine(RiskEngine):
    """Records whether each score ran on the event-loop thread."""

    def __init__(self, settings: Settings, **kwargs) -> None:
        super().__init__(settings, **kwargs)
        self.on_loop: list[bool] = []

    def score_detailed(self, txn, update_state=True):
        self.on_loop.append(_on_event_loop())
        return super().score_detailed(txn, update_state=update_state)


# --- settings -------------------------------------------------------------------------


def test_default_is_auto():
    assert Settings().score_execution == "auto"


def test_rejects_unknown_mode():
    with pytest.raises(ValueError, match="score_execution"):
        Settings(score_execution="sometimes")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(None, "auto"), ("", "auto"), (" Inline ", "inline"), ("THREADPOOL", "threadpool")],
)
def test_from_env(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv("FRE_SCORE_EXECUTION", raising=False)
    else:
        monkeypatch.setenv("FRE_SCORE_EXECUTION", raw)
    assert Settings.from_env().score_execution == expected


# --- resolution -----------------------------------------------------------------------


@pytest.mark.parametrize("idem", [None, IdempotencyCache(10)], ids=["no-idem", "mem-idem"])
def test_auto_is_inline_for_in_memory_backends(idem):
    assert resolve_score_execution("auto", VelocityStore(), idem) is ScoreExecution.INLINE


def test_auto_is_threadpool_for_redis_velocity():
    assert resolve_score_execution("auto", _redis_store(), None) is ScoreExecution.THREADPOOL


def test_auto_is_threadpool_for_shared_idempotency():
    shared = object()  # anything that is not the in-memory cache may block on I/O
    got = resolve_score_execution("auto", VelocityStore(), shared)  # type: ignore[arg-type]
    assert got is ScoreExecution.THREADPOOL


def test_threadpool_is_always_honoured():
    assert resolve_score_execution("threadpool", VelocityStore(), None) is (
        ScoreExecution.THREADPOOL
    )


def test_inline_with_network_backend_fails_fast():
    with pytest.raises(ValueError, match="block the event loop"):
        resolve_score_execution("inline", _redis_store(), None)


def test_unknown_mode_rejected():
    with pytest.raises(ValueError, match="unknown"):
        resolve_score_execution("bogus", VelocityStore(), None)


def test_app_refuses_to_start_inline_on_redis():
    settings = Settings(score_execution="inline")
    app = create_app(settings, engine=RiskEngine(settings, store=_redis_store()))
    with pytest.raises(ValueError, match="block the event loop"), TestClient(app):
        pass


# --- where scoring runs ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("mode", "expect_loop"), [("auto", True), ("inline", True), ("threadpool", False)]
)
def test_score_runs_where_configured(mode, expect_loop):
    settings = Settings(score_execution=mode)
    eng = LoopProbeEngine(settings)
    with TestClient(create_app(settings, engine=eng)) as c:
        assert c.get("/ready").json()["score_execution"] == ("inline" if expect_loop else mode)
        assert c.post("/v1/score", json=make_txn(transaction_id="t1")).status_code == 200
        assert c.post("/v1/score", json=make_txn()).status_code == 200  # no id: no cache
    assert eng.on_loop == [expect_loop, expect_loop]


def test_auto_with_redis_velocity_scores_off_the_loop():
    settings = Settings()
    eng = LoopProbeEngine(settings, store=_redis_store())
    with TestClient(create_app(settings, engine=eng)) as c:
        assert c.get("/ready").json()["score_execution"] == "threadpool"
        assert c.post("/v1/score", json=make_txn()).status_code == 200
    assert eng.on_loop == [False]


def test_batch_endpoint_still_runs_in_the_pool():
    settings = Settings(score_execution="inline")
    eng = LoopProbeEngine(settings)
    with TestClient(create_app(settings, engine=eng)) as c:
        r = c.post("/v1/score/batch", json={"transactions": [make_txn(), make_txn()]})
        assert r.status_code == 200
    assert eng.on_loop == [False, False]


# --- identical results in both modes --------------------------------------------------


def _sequence() -> list[dict]:
    # One account, a velocity burst, a drain, a retry (replay) and an id-less request.
    txns = [make_txn(transaction_id=f"s{i}", amount=100.0 + i, step=10 + i % 2) for i in range(6)]
    txns.append(fraud_txn(transaction_id="s-drain", nameOrig="C100000001", step=11))
    txns.append(txns[2])  # retry
    txns.append(make_txn(amount=55.0, step=12))
    return txns


@pytest.mark.parametrize("with_model", [False, True], ids=["rules", "model"])
def test_inline_and_threadpool_give_identical_responses(toy_model, with_model):
    bodies: dict[str, list] = {}
    for mode in ("inline", "threadpool"):
        settings = Settings(score_execution=mode)
        eng = RiskEngine(settings, model=toy_model if with_model else None)
        with TestClient(create_app(settings, engine=eng)) as c:
            out = []
            for t in _sequence():
                r = c.post("/v1/score", json=t)
                assert r.status_code == 200
                body = r.json()
                body.pop("latency_ms")
                out.append((body, r.headers.get("x-idempotent-replay")))
            bodies[mode] = out
            metrics = c.get("/metrics").text
            assert "fre_idempotent_replays_total 1" in metrics
    assert bodies["inline"] == bodies["threadpool"]
    assert bodies["inline"][7][1] == "true"  # the retry replayed in both modes


def test_inline_conflict_is_409():
    with TestClient(create_app(Settings(score_execution="inline"))) as c:
        assert c.post("/v1/score", json=make_txn(transaction_id="x")).status_code == 200
        r = c.post("/v1/score", json=make_txn(transaction_id="x", amount=1.0))
        assert r.status_code == 409


# --- concurrent duplicate: never wait on the loop -------------------------------------


def _fp(payload: dict) -> str:
    return fingerprint(Transaction(**payload).model_dump())


def test_claim_nowait_semantics():
    cache = IdempotencyCache(10)
    assert cache.claim_nowait("a", "fp").status is LookupStatus.CLAIMED
    with pytest.raises(ClaimInFlightError):
        cache.claim_nowait("a", "fp")
    with pytest.raises(IdempotencyConflictError):
        cache.claim_nowait("a", "other")
    cache.complete("a", _result("a"))
    replay = cache.claim_nowait("a", "fp")
    assert replay.status is LookupStatus.REPLAY
    assert replay.result == _result("a")
    assert cache.replays == 1


def test_in_flight_duplicate_falls_back_to_pool_and_replays():
    """A duplicate arriving while the id is mid-scoring elsewhere must wait for it in a
    worker thread (not on the loop) and then replay the original result."""
    settings = Settings(score_execution="inline")
    eng = LoopProbeEngine(settings)
    app = create_app(settings, engine=eng)
    payload = make_txn(transaction_id="dup")
    with TestClient(app) as c:
        cache: IdempotencyCache = app.state.idempotency
        cache.claim("dup", _fp(payload))  # another request is "scoring" it
        original = _result("dup")

        def finish() -> None:
            time.sleep(0.1)
            cache.complete("dup", original)

        th = threading.Thread(target=finish)
        th.start()
        r = c.post("/v1/score", json=payload)
        th.join()
        assert r.status_code == 200
        assert r.headers["x-idempotent-replay"] == "true"
        assert r.json()["transaction_id"] == "dup"
        assert c.get("/health").status_code == 200
    assert eng.on_loop == []  # never re-scored


def test_in_flight_duplicate_times_out_with_503():
    app = create_app(Settings(score_execution="inline"))
    payload = make_txn(transaction_id="stuck")
    with TestClient(app) as c:
        cache: IdempotencyCache = app.state.idempotency
        cache.wait_timeout_s = 0.01
        cache.claim("stuck", _fp(payload))
        r = c.post("/v1/score", json=payload)
        assert r.status_code == 503
        assert r.headers["retry-after"] == "1"


def test_inline_failure_releases_claim():
    class Boom(RiskEngine):
        calls = 0

        def score_detailed(self, txn, update_state=True):
            Boom.calls += 1
            if Boom.calls == 1:
                raise RuntimeError("boom")
            return super().score_detailed(txn, update_state=update_state)

    settings = Settings(score_execution="inline")
    with TestClient(
        create_app(settings, engine=Boom(settings)), raise_server_exceptions=False
    ) as c:
        assert c.post("/v1/score", json=make_txn(transaction_id="f")).status_code == 500
        r = c.post("/v1/score", json=make_txn(transaction_id="f"))
        assert r.status_code == 200
        assert "x-idempotent-replay" not in r.headers
