"""FRE_SCORE_EXECUTION for POST /v2/score: inline, threadpool and async (redis.asyncio).

The v2 pre-authorisation path follows the same execution modes as /v1/score. Only *where*
it runs changes: the ``v2:`` velocity / idempotency namespaces, the prior-only snapshot,
the rulebook and the 409 / 503 error contract must be identical in every mode.
"""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Any

import fakeredis
import pytest
from fastapi.testclient import TestClient

import fraud_engine.api as api_module
from fraud_engine.api import create_app
from fraud_engine.config import Settings
from fraud_engine.idempotency import IdempotencyCache, fingerprint
from fraud_engine.idempotency_redis import RedisIdempotencyStore
from fraud_engine.idempotency_redis_async import AsyncRedisIdempotencyStore
from fraud_engine.preauth_rules import PreAuthTransaction
from fraud_engine.schemas import RiskResult
from fraud_engine.scoring import RiskEngine
from fraud_engine.state import VelocityStore
from fraud_engine.state_redis import RedisVelocityStore
from fraud_engine.state_redis_async import AsyncRedisVelocityStore

from .conftest import make_txn
from .test_preauth_rules import transaction


def _on_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


class LoopProbeStore(VelocityStore):
    """In-memory store that records whether each v2 velocity update ran on the loop."""

    def __init__(self, *args: Any, fail_once: bool = False, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.on_loop: list[bool] = []
        self.fail_once = fail_once

    def snapshot_and_record(self, name_orig, name_dest, step, amount):
        self.on_loop.append(_on_event_loop())
        if self.fail_once:
            self.fail_once = False
            raise RuntimeError("velocity backend down")
        return super().snapshot_and_record(name_orig, name_dest, step, amount)


class NoSyncRedisStore(RedisVelocityStore):
    """Fails if the v2 path falls back to the blocking Redis client in async mode."""

    def snapshot_and_record(self, name_orig, name_dest, step, amount):
        raise AssertionError("blocking velocity client used in async mode")


class FlakyAsyncStore(AsyncRedisVelocityStore):
    fail_once = False

    async def snapshot_and_record(self, name_orig, name_dest, step, amount):
        if self.fail_once:
            self.fail_once = False
            raise RuntimeError("redis down")
        return await super().snapshot_and_record(name_orig, name_dest, step, amount)


def _fp(payload: dict) -> str:
    return fingerprint(PreAuthTransaction.model_validate(payload).model_dump(mode="json"))


def _memory_app(mode: str, store: VelocityStore | None = None, **settings_kw: Any):
    settings = Settings(score_execution=mode, **settings_kw)
    engine = RiskEngine(settings, store=store) if store is not None else None
    return create_app(settings, engine=engine)


def _async_app(
    monkeypatch: pytest.MonkeyPatch | None = None,
    *,
    redis_idempotency: bool = False,
    sync_store_cls: type[RedisVelocityStore] = RedisVelocityStore,
    **settings_kw: Any,
):
    """An async-mode app on one fake Redis server; returns (app, server, async store)."""
    server = fakeredis.FakeServer()
    settings = Settings(
        velocity_backend="redis",
        score_execution="async",
        idempotency_backend="redis" if redis_idempotency else "memory",
        **settings_kw,
    )
    sync = sync_store_cls(fakeredis.FakeRedis(server=server))
    astore = FlakyAsyncStore.mirroring(sync, fakeredis.FakeAsyncRedis(server=server))
    if redis_idempotency:
        assert monkeypatch is not None
        monkeypatch.setattr(
            RedisIdempotencyStore,
            "from_url",
            classmethod(
                lambda cls, url, **kw: cls(
                    fakeredis.FakeRedis(server=server), **{"poll_interval_s": 0.005, **kw}
                )
            ),
        )
        monkeypatch.setattr(
            AsyncRedisIdempotencyStore,
            "from_url",
            staticmethod(
                lambda url, **kw: AsyncRedisIdempotencyStore(
                    fakeredis.FakeAsyncRedis(server=server), **kw
                )
            ),
        )
    app = create_app(settings, engine=RiskEngine(settings, store=sync), async_velocity=astore)
    return app, server, astore


def _v2_count(server: fakeredis.FakeServer, orig: str = "C1", step: int = 10) -> int:
    reader = RedisVelocityStore(fakeredis.FakeRedis(server=server))
    return reader.snapshot(f"v2:{orig}", "nobody", step).orig_txn_count


# --- where v2 scoring runs ------------------------------------------------------------


@pytest.mark.parametrize(
    ("mode", "expect_loop"), [("auto", True), ("inline", True), ("threadpool", False)]
)
def test_v2_runs_where_configured(mode, expect_loop):
    store = LoopProbeStore()
    with TestClient(_memory_app(mode, store)) as c:
        assert c.post("/v2/score", json=transaction(transaction_id="a")).status_code == 200
        assert c.post("/v2/score", json=transaction(transaction_id="b")).status_code == 200
    assert store.on_loop == [expect_loop, expect_loop]


def test_v2_async_mode_awaits_redis_and_never_uses_worker_pool(monkeypatch):
    app, server, _ = _async_app(
        monkeypatch, redis_idempotency=True, sync_store_cls=NoSyncRedisStore
    )

    async def no_pool(*args, **kwargs):
        raise AssertionError("worker pool used in async mode")

    monkeypatch.setattr(api_module, "run_in_threadpool", no_pool)
    with TestClient(app) as c:
        assert c.get("/ready").json()["score_execution"] == "async"
        payload = transaction(transaction_id="dup")
        first = c.post("/v2/score", json=payload)
        assert first.status_code == 200, first.text
        retry = c.post("/v2/score", json=payload)
        assert retry.headers.get("x-idempotent-replay") == "true"
        assert retry.json() == first.json()
        conflict = c.post("/v2/score", json={**payload, "amount": 101})
        assert conflict.status_code == 409
        assert "different payload" in conflict.json()["detail"]
    assert _v2_count(server) == 1  # recorded once, under the v2 namespace


def test_v2_async_mode_with_memory_idempotency_records_on_shared_state():
    app, server, _ = _async_app(sync_store_cls=NoSyncRedisStore)
    with TestClient(app) as c:
        for i in range(3):
            assert c.post("/v2/score", json=transaction(transaction_id=f"t{i}")).status_code == 200
    assert _v2_count(server) == 3


# --- identical responses in every mode ------------------------------------------------


def _sequence() -> list[dict]:
    txns = [transaction(transaction_id=f"s{i}", amount=100.0 + 300 * i) for i in range(5)]
    txns.append(transaction(transaction_id="s-drain", amount=1_000.0, available_balance=1_000.0))
    txns.append(txns[2])  # retry → replay
    return txns


def _run(client: TestClient) -> list[tuple[dict, str | None]]:
    out = []
    for t in _sequence():
        r = client.post("/v2/score", json=t)
        assert r.status_code == 200, r.text
        body = r.json()
        body.pop("latency_ms", None)
        out.append((body, r.headers.get("x-idempotent-replay")))
    conflict = client.post("/v2/score", json={**_sequence()[0], "amount": 1.0})
    assert conflict.status_code == 409
    return out


def test_v2_identical_responses_across_execution_modes(monkeypatch):
    results = {}
    for mode in ("inline", "threadpool"):
        with TestClient(_memory_app(mode)) as c:
            results[mode] = _run(c)
    app, _, _ = _async_app()
    with TestClient(app) as c:
        results["async-memory-idem"] = _run(c)
    app, _, _ = _async_app(monkeypatch, redis_idempotency=True)
    with TestClient(app) as c:
        results["async-redis-idem"] = _run(c)
    baseline = results["inline"]
    assert any(body["rule_hits"] for body, _ in baseline)  # velocity rules actually fire
    assert baseline[-1][1] == "true"
    for mode, got in results.items():
        assert got == baseline, mode


# --- idempotency contract per mode ----------------------------------------------------


@pytest.mark.parametrize("mode", ["inline", "threadpool", "async"])
def test_v2_requires_idempotency_in_every_mode(mode):
    if mode == "async":
        app, _, _ = _async_app(idempotency_capacity=0)
    else:
        app = _memory_app(mode, idempotency_capacity=0)
    with TestClient(app) as c:
        r = c.post("/v2/score", json=transaction())
        assert r.status_code == 503
        assert "Idempotency is required" in r.json()["detail"]


def test_v2_inline_in_flight_duplicate_waits_off_loop_and_replays():
    store = LoopProbeStore()
    app = _memory_app("inline", store)
    payload = transaction(transaction_id="dup")
    with TestClient(app) as c:
        cache: IdempotencyCache = app.state.idempotency
        cache.claim("v2:dup", _fp(payload))  # another request is "scoring" it
        original = c.post("/v2/score", json=transaction(transaction_id="other")).json()

        def finish() -> None:
            time.sleep(0.1)
            cache.complete("v2:dup", RiskResult(**original))

        th = threading.Thread(target=finish)
        th.start()
        r = c.post("/v2/score", json=payload)
        th.join()
        assert r.status_code == 200
        assert r.headers["x-idempotent-replay"] == "true"
        assert c.get("/health").status_code == 200
    assert store.on_loop == [True]  # only "other" was scored; the duplicate never was


@pytest.mark.parametrize("mode", ["inline", "async"])
def test_v2_in_flight_duplicate_times_out_with_503(mode):
    app = _memory_app("inline") if mode == "inline" else _async_app()[0]
    payload = transaction(transaction_id="stuck")
    with TestClient(app) as c:
        cache: IdempotencyCache = app.state.idempotency
        cache.wait_timeout_s = 0.01
        cache.claim("v2:stuck", _fp(payload))
        r = c.post("/v2/score", json=payload)
        assert r.status_code == 503
        assert r.headers["retry-after"] == "1"
        assert "still being scored" in r.json()["detail"]


def test_v2_async_in_flight_duplicate_with_memory_idempotency_replays():
    app, _, _ = _async_app()
    payload = transaction(transaction_id="inflight")
    with TestClient(app) as c:
        cache: IdempotencyCache = app.state.idempotency
        cache.claim("v2:inflight", _fp(payload))
        original = c.post("/v2/score", json=transaction(transaction_id="other")).json()
        timer = threading.Timer(0.1, cache.complete, args=("v2:inflight", RiskResult(**original)))
        timer.start()
        r = c.post("/v2/score", json=payload)
        timer.join()
        assert r.status_code == 200
        assert r.headers["x-idempotent-replay"] == "true"


def test_v2_async_redis_idempotency_in_flight_times_out_with_503(monkeypatch):
    app, server, _ = _async_app(monkeypatch, redis_idempotency=True)
    payload = transaction(transaction_id="inflight")
    with TestClient(app) as c:
        app.state.async_idempotency.wait_timeout_s = 0.05
        other = RedisIdempotencyStore(fakeredis.FakeRedis(server=server))
        other.claim("v2:inflight", _fp(payload))  # another replica holds the claim
        r = c.post("/v2/score", json=payload)
        assert r.status_code == 503
        assert r.headers["retry-after"] == "1"


def test_v2_inline_failure_releases_claim():
    store = LoopProbeStore(fail_once=True)
    with TestClient(_memory_app("inline", store), raise_server_exceptions=False) as c:
        payload = transaction(transaction_id="f")
        assert c.post("/v2/score", json=payload).status_code == 500
        r = c.post("/v2/score", json=payload)
        assert r.status_code == 200
        assert "x-idempotent-replay" not in r.headers


@pytest.mark.parametrize("redis_idempotency", [False, True], ids=["memory-idem", "redis-idem"])
def test_v2_async_failure_releases_claim(monkeypatch, redis_idempotency):
    app, server, astore = _async_app(monkeypatch, redis_idempotency=redis_idempotency)
    astore.fail_once = True
    with TestClient(app, raise_server_exceptions=False) as c:
        payload = transaction(transaction_id="retry-me")
        assert c.post("/v2/score", json=payload).status_code == 500
        r = c.post("/v2/score", json=payload)
        assert r.status_code == 200
        assert "x-idempotent-replay" not in r.headers
    assert _v2_count(server) == 1


def test_v1_and_v2_stay_isolated_in_async_mode():
    app, server, _ = _async_app()
    with TestClient(app) as c:
        legacy = make_txn(transaction_id="same-id", nameOrig="C1", step=10)
        assert c.post("/v1/score", json=legacy).status_code == 200
        assert c.post("/v2/score", json=transaction(transaction_id="same-id")).status_code == 200
    reader = RedisVelocityStore(fakeredis.FakeRedis(server=server))
    assert reader.snapshot("C1", "nobody", 10).orig_txn_count == 1
    assert reader.snapshot("v2:C1", "nobody", 10).orig_txn_count == 1
