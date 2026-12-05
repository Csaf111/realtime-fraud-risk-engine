"""Async Redis idempotency client and FRE_SCORE_EXECUTION=async with the shared store.

The async client must be a drop-in for the blocking one on the same Redis: identical
entries, replays and conflicts across clients, lease takeover, and a ``/v1/score`` path
that never leaves the event loop.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import fakeredis
import pytest
from fastapi.testclient import TestClient
from redis.exceptions import WatchError

import fraud_engine.api as api_module
from fraud_engine.api import create_app
from fraud_engine.config import Settings
from fraud_engine.execution import ScoreExecution, resolve_score_execution
from fraud_engine.idempotency import (
    AsyncIdempotencyBackend,
    IdempotencyConflictError,
    LookupStatus,
    fingerprint,
)
from fraud_engine.idempotency_redis import (
    _CAS_ATTEMPTS,
    IdempotencyCounters,
    RedisIdempotencyStore,
)
from fraud_engine.idempotency_redis_async import AsyncRedisIdempotencyStore
from fraud_engine.schemas import Transaction
from fraud_engine.scoring import RiskEngine
from fraud_engine.state_redis import RedisVelocityStore
from fraud_engine.state_redis_async import AsyncRedisVelocityStore

from .conftest import make_txn
from .test_idempotency import _metric, _result


def _pair(server: fakeredis.FakeServer, **kwargs: Any):
    kwargs.setdefault("poll_interval_s", 0.005)
    sync = RedisIdempotencyStore(fakeredis.FakeRedis(server=server), **kwargs)
    return sync, AsyncRedisIdempotencyStore.mirroring(sync, fakeredis.FakeAsyncRedis(server=server))


def _async(server: fakeredis.FakeServer, **kwargs: Any) -> AsyncRedisIdempotencyStore:
    kwargs.setdefault("poll_interval_s", 0.005)
    return AsyncRedisIdempotencyStore(fakeredis.FakeAsyncRedis(server=server), **kwargs)


# --- store --------------------------------------------------------------------------------


def test_implements_async_protocol():
    store = _async(fakeredis.FakeServer())
    assert isinstance(store, AsyncIdempotencyBackend)
    assert asyncio.iscoroutinefunction(store.claim)


def test_validates_like_sync_store():
    with pytest.raises(ValueError):
        AsyncRedisIdempotencyStore(fakeredis.FakeAsyncRedis(), ttl_seconds=0)
    with pytest.raises(ValueError):
        AsyncRedisIdempotencyStore(fakeredis.FakeAsyncRedis(), poll_interval_s=0)


def test_mirroring_copies_layout_and_shares_counters():
    sync = RedisIdempotencyStore(
        fakeredis.FakeRedis(),
        ttl_seconds=60,
        key_prefix="x:idem",
        lease_seconds=2.0,
        wait_timeout_s=1.0,
        poll_interval_s=0.1,
    )
    mirror = AsyncRedisIdempotencyStore.mirroring(sync, fakeredis.FakeAsyncRedis())
    for attr in ("ttl_seconds", "key_prefix", "lease_seconds", "wait_timeout_s"):
        assert getattr(mirror, attr) == getattr(sync, attr)
    assert mirror.poll_interval_s == sync.poll_interval_s
    assert mirror.counters is sync.counters
    assert isinstance(sync.counters, IdempotencyCounters)


def test_from_url_builds_asyncio_client():
    store = AsyncRedisIdempotencyStore.from_url("redis://localhost:6379/0", key_prefix="k:i")
    assert store.key_prefix == "k:i"
    assert type(store.client).__module__.startswith("redis.asyncio")
    asyncio.run(store.aclose())


def test_async_claim_replays_on_sync_client_and_vice_versa():
    server = fakeredis.FakeServer()
    sync, astore = _pair(server)

    async def run():
        assert (await astore.claim("a1", "fp")).status is LookupStatus.CLAIMED
        await astore.complete("a1", _result("a1", 0.42))
        sync.claim("s1", "fp")
        sync.complete("s1", _result("s1", 0.7))
        return await astore.claim("s1", "fp")

    from_sync = asyncio.run(run())
    assert from_sync.status is LookupStatus.REPLAY and from_sync.result == _result("s1", 0.7)
    from_async = sync.claim("a1", "fp")
    assert from_async.status is LookupStatus.REPLAY and from_async.result == _result("a1", 0.42)
    assert sync.replays == 2 and astore.replays == 2  # one shared counter set


def test_entries_are_byte_compatible_with_sync_client():
    server = fakeredis.FakeServer()
    sync, astore = _pair(server, key_prefix="ns:idem", ttl_seconds=60)

    async def run():
        await astore.claim("t1", "fp")
        pending = json.loads(await astore.client.get("ns:idem:t1"))
        await astore.complete("t1", _result("t1"))
        return pending, json.loads(await astore.client.get("ns:idem:t1"))

    pending, done = asyncio.run(run())
    assert set(pending) == {"fp", "token", "result"} and pending["result"] is None
    assert done["fp"] == "fp" and done["token"] == pending["token"]
    assert done["result"] == _result("t1").model_dump(mode="json")
    assert 0 < sync.client.ttl("ns:idem:t1") <= 60


def test_conflict_on_either_client():
    server = fakeredis.FakeServer()
    sync, astore = _pair(server)
    sync.claim("t1", "fp-a")  # still pending

    async def run():
        with pytest.raises(IdempotencyConflictError):
            await astore.claim("t1", "fp-b")

    asyncio.run(run())
    assert sync.conflicts == 1


def test_release_lets_another_client_claim_and_noops_are_safe():
    server = fakeredis.FakeServer()
    sync, astore = _pair(server)

    async def run():
        await astore.release("never-claimed")
        await astore.complete("never-claimed", _result("never-claimed"))
        await astore.claim("t1", "fp")
        await astore.release("t1")

    asyncio.run(run())
    assert sync.client.get(sync._key("never-claimed")) is None
    assert sync.claim("t1", "fp").status is LookupStatus.CLAIMED


def test_waiting_duplicate_does_not_block_the_loop():
    """A duplicate polls with asyncio.sleep: other coroutines keep running meanwhile."""
    server = fakeredis.FakeServer()
    a, b = _async(server), _async(server, wait_timeout_s=2.0)
    ticks: list[int] = []

    async def ticker():
        for i in range(5):
            ticks.append(i)
            await asyncio.sleep(0.01)

    async def finish_later():
        await asyncio.sleep(0.08)
        await a.complete("t1", _result("t1", 0.3))

    async def run():
        await a.claim("t1", "fp")
        waiter = asyncio.create_task(b.claim("t1", "fp"))
        await asyncio.gather(ticker(), finish_later())
        return await waiter, ticks[:]

    lookup, seen = asyncio.run(run())
    assert seen == [0, 1, 2, 3, 4]  # the loop ran while b was waiting
    assert lookup.status is LookupStatus.REPLAY and lookup.result.risk_score == 0.3


def test_waiter_takes_over_after_release_and_times_out_otherwise():
    server = fakeredis.FakeServer()
    a, b = _async(server), _async(server, wait_timeout_s=1.0)
    c = _async(server, wait_timeout_s=0.05)

    async def run():
        await a.claim("t1", "fp")
        waiter = asyncio.create_task(b.claim("t1", "fp"))
        await asyncio.sleep(0.03)
        await a.release("t1")
        taken = await waiter
        with pytest.raises(TimeoutError):
            await c.claim("t1", "fp")  # b now holds it
        return taken

    assert asyncio.run(run()).status is LookupStatus.CLAIMED


def test_expired_lease_taken_over_and_stale_claimant_cannot_overwrite():
    server = fakeredis.FakeServer()
    a = _async(server, lease_seconds=0.05)
    sync = RedisIdempotencyStore(fakeredis.FakeRedis(server=server))

    async def run():
        await a.claim("t1", "fp")
        await asyncio.sleep(0.1)  # a's replica stalled: the lease expires
        assert sync.claim("t1", "fp").status is LookupStatus.CLAIMED
        await a.complete("t1", _result("t1", 0.9))  # late, stale claimant
        assert a.lease_lost == 1
        await a.release("t1")  # no-op: no longer ours

    asyncio.run(run())
    sync.complete("t1", _result("t1", 0.2))
    lookup = RedisIdempotencyStore(fakeredis.FakeRedis(server=server)).claim("t1", "fp")
    assert lookup.result.risk_score == 0.2


class _FlakyPipeline:
    """Wraps an async pipeline; ``execute`` raises ``WatchError`` the first ``fail`` times."""

    failures = 0

    def __init__(self, inner: Any, fail: int) -> None:
        self._inner, self._fail = inner, fail

    async def __aenter__(self):
        await self._inner.__aenter__()
        return self

    async def __aexit__(self, *exc):
        return await self._inner.__aexit__(*exc)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    async def execute(self):
        if _FlakyPipeline.failures < self._fail:
            _FlakyPipeline.failures += 1
            await self._inner.reset()
            raise WatchError("simulated contention")
        return await self._inner.execute()


def _flaky(store: AsyncRedisIdempotencyStore, fail: int) -> None:
    _FlakyPipeline.failures = 0
    real = store.client.pipeline

    def pipeline(transaction: bool = True):
        return _FlakyPipeline(real(transaction=transaction), fail)

    store.client.pipeline = pipeline  # type: ignore[method-assign]


def test_complete_retries_after_watch_contention():
    server = fakeredis.FakeServer()
    sync, astore = _pair(server)
    _flaky(astore, fail=2)

    async def run():
        await astore.claim("t1", "fp")
        await astore.complete("t1", _result("t1"))

    asyncio.run(run())
    assert astore.lease_lost == 0
    assert sync.claim("t1", "fp").status is LookupStatus.REPLAY


def test_persistent_contention_leaves_lease_to_expire():
    server = fakeredis.FakeServer()
    sync, astore = _pair(server)
    _flaky(astore, fail=_CAS_ATTEMPTS + 5)

    async def run():
        await astore.claim("t1", "fp")
        await astore.complete("t1", _result("t1"))

    asyncio.run(run())
    assert astore.lease_lost == 1
    entry = json.loads(sync.client.get(sync._key("t1")))
    assert entry["result"] is None  # never overwritten without proof of ownership


def test_ping():
    asyncio.run(_async(fakeredis.FakeServer()).ping())


# --- execution mode -----------------------------------------------------------------------


def test_resolve_async_accepts_redis_idempotency():
    velocity = RedisVelocityStore(fakeredis.FakeRedis())
    idem = RedisIdempotencyStore(fakeredis.FakeRedis())
    assert resolve_score_execution("async", velocity, idem) is ScoreExecution.ASYNC
    assert resolve_score_execution("auto", velocity, idem) is ScoreExecution.THREADPOOL
    with pytest.raises(ValueError, match="inline"):
        resolve_score_execution("inline", velocity, idem)


# --- API ----------------------------------------------------------------------------------


class _NoThreadEngine(RiskEngine):
    """Fails if /v1/score falls back to the blocking sync path."""

    def score_detailed(self, txn, update_state=True):
        raise AssertionError("sync scoring path used in async mode")


def _settings(**kw: Any) -> Settings:
    return Settings(
        velocity_backend="redis",
        idempotency_backend="redis",
        score_execution="async",
        **kw,
    )


def _async_app(server, monkeypatch, engine_cls=RiskEngine, inject=True, **settings_kw):
    settings = _settings(**settings_kw)
    sync = RedisVelocityStore(fakeredis.FakeRedis(server=server))
    engine = engine_cls(settings, store=sync)
    monkeypatch.setattr(
        RedisIdempotencyStore,
        "from_url",
        classmethod(
            lambda cls, url, **kw: cls(
                fakeredis.FakeRedis(server=server), **{"poll_interval_s": 0.005, **kw}
            )
        ),
    )
    avel = AsyncRedisVelocityStore.mirroring(sync, fakeredis.FakeAsyncRedis(server=server))
    app = create_app(settings, engine=engine, async_velocity=avel)
    if inject:
        # Build the mirror at startup, once the blocking store exists.
        built: list[AsyncRedisIdempotencyStore] = []

        def from_url(url, **kwargs):
            store = AsyncRedisIdempotencyStore(fakeredis.FakeAsyncRedis(server=server), **kwargs)
            built.append(store)
            return store

        monkeypatch.setattr(AsyncRedisIdempotencyStore, "from_url", staticmethod(from_url))
        app.state.built_async_idempotency = built
    return app, sync


def _threadpool_replica(server, monkeypatch) -> TestClient:
    settings = Settings(velocity_backend="redis", idempotency_backend="redis")
    velocity = RedisVelocityStore(fakeredis.FakeRedis(server=server))
    return TestClient(create_app(settings, engine=RiskEngine(settings, store=velocity)))


def test_api_async_mode_with_redis_idempotency_never_uses_worker_pool(monkeypatch):
    server = fakeredis.FakeServer()
    app, sync = _async_app(server, monkeypatch, _NoThreadEngine)

    async def no_pool(*args, **kwargs):
        raise AssertionError("worker pool used in async mode")

    monkeypatch.setattr(api_module, "run_in_threadpool", no_pool)
    with TestClient(app) as client:
        assert client.get("/ready").json()["score_execution"] == "async"
        assert isinstance(app.state.async_idempotency, AsyncRedisIdempotencyStore)
        txn = make_txn(step=1, transaction_id="dup")
        first = client.post("/v1/score", json=txn)
        assert first.status_code == 200, first.text
        again = client.post("/v1/score", json=txn)
        assert again.headers.get("x-idempotent-replay") == "true"
        assert again.json() == first.json()
        assert client.post("/v1/score", json={**txn, "amount": 1.0}).status_code == 409
        metrics = client.get("/metrics").text
        assert _metric(metrics, "fre_idempotent_replays_total") == 1
        assert _metric(metrics, "fre_idempotency_conflicts_total") == 1
    assert sync.snapshot("C100000001", "nobody", 1).orig_txn_count == 1  # recorded once
    # The app built (and owned) the async idempotency client from FRE_REDIS_URL.
    assert len(app.state.built_async_idempotency) == 1


def test_api_async_replica_and_threadpool_replica_share_idempotency(monkeypatch):
    server = fakeredis.FakeServer()
    app, sync = _async_app(server, monkeypatch)
    with TestClient(app) as a, _threadpool_replica(server, monkeypatch) as b:
        txn = make_txn(step=3, transaction_id="tx-1")
        first = a.post("/v1/score", json=txn)  # async replica claims and completes
        retry = b.post("/v1/score", json=txn)  # blocking replica replays it
        assert retry.headers.get("x-idempotent-replay") == "true"
        assert retry.json() == first.json()

        txn2 = make_txn(step=3, transaction_id="tx-2")
        first2 = b.post("/v1/score", json=txn2)
        retry2 = a.post("/v1/score", json=txn2)
        assert retry2.headers.get("x-idempotent-replay") == "true"
        assert retry2.json() == first2.json()
    assert sync.snapshot("C100000001", "nobody", 3).orig_txn_count == 2


def test_api_async_mode_releases_shared_claim_on_failure(monkeypatch):
    class Boom(RiskEngine):
        fail = True

        async def score_detailed_async(self, txn, store, update_state=True):
            if Boom.fail:
                Boom.fail = False
                raise RuntimeError("boom")
            return await super().score_detailed_async(txn, store, update_state)

    server = fakeredis.FakeServer()
    app, _ = _async_app(server, monkeypatch, Boom)
    with TestClient(app, raise_server_exceptions=False) as client:
        txn = make_txn(step=1, transaction_id="retry-me")
        assert client.post("/v1/score", json=txn).status_code == 500
        assert client.post("/v1/score", json=txn).status_code == 200


def test_api_async_mode_in_flight_duplicate_times_out_with_503(monkeypatch):
    server = fakeredis.FakeServer()
    app, _ = _async_app(server, monkeypatch)
    with TestClient(app) as client:
        app.state.async_idempotency.wait_timeout_s = 0.05
        other = RedisIdempotencyStore(fakeredis.FakeRedis(server=server))
        txn = make_txn(step=1, transaction_id="inflight")
        other.claim("inflight", fingerprint(Transaction(**txn).model_dump()))
        r = client.post("/v1/score", json=txn)
        assert r.status_code == 503
        assert r.headers["retry-after"] == "1"


def test_api_async_mode_uses_injected_client(monkeypatch):
    server = fakeredis.FakeServer()
    settings = _settings()
    sync = RedisVelocityStore(fakeredis.FakeRedis(server=server))
    monkeypatch.setattr(
        RedisIdempotencyStore,
        "from_url",
        classmethod(lambda cls, url, **kw: cls(fakeredis.FakeRedis(server=server), **kw)),
    )
    injected = _async(server)
    app = create_app(
        settings,
        engine=RiskEngine(settings, store=sync),
        async_velocity=AsyncRedisVelocityStore.mirroring(
            sync, fakeredis.FakeAsyncRedis(server=server)
        ),
        async_idempotency=injected,
    )
    with TestClient(app) as client:
        txn = make_txn(step=1, transaction_id="inj")
        client.post("/v1/score", json=txn)
        assert client.post("/v1/score", json=txn).headers.get("x-idempotent-replay") == "true"
        assert app.state.async_idempotency is injected
    assert injected.replays == 1


def test_threadpool_mode_builds_no_async_idempotency_client(monkeypatch):
    server = fakeredis.FakeServer()
    with _threadpool_replica(server, monkeypatch) as client:
        assert client.app.state.async_idempotency is None
