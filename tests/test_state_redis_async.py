"""Async Redis velocity client and FRE_SCORE_EXECUTION=async.

The async store must be a drop-in for the sync one on the same Redis: identical snapshots,
byte-identical keys/members, atomic under concurrency, and identical engine results.
"""

from __future__ import annotations

import asyncio
import inspect
import random
import threading
from typing import Any

import fakeredis
import pytest
from fastapi.testclient import TestClient
from redis.exceptions import WatchError

from fraud_engine.api import create_app
from fraud_engine.config import Settings
from fraud_engine.execution import ScoreExecution, resolve_score_execution
from fraud_engine.idempotency import IdempotencyCache, fingerprint
from fraud_engine.schemas import Transaction
from fraud_engine.scoring import RiskEngine
from fraud_engine.state import AsyncVelocityBackend, VelocityStore
from fraud_engine.state_redis import RedisVelocityStore, VelocityContentionError
from fraud_engine.state_redis_async import AsyncRedisVelocityStore

from .conftest import fraud_txn, make_txn

MODES = ["lua", "watch"]


def _pair(server: fakeredis.FakeServer, **kwargs: Any):
    sync = RedisVelocityStore(fakeredis.FakeRedis(server=server), **kwargs)
    return sync, AsyncRedisVelocityStore.mirroring(sync, fakeredis.FakeAsyncRedis(server=server))


def _dump(client: fakeredis.FakeRedis) -> dict[bytes, list[tuple[bytes, float]]]:
    out: dict[bytes, list[tuple[bytes, float]]] = {}
    for key in sorted(client.scan_iter(match="fre:velocity:*")):
        if client.type(key) == b"zset":
            out[key] = client.zrange(key, 0, -1, withscores=True)
        else:
            out[key] = [(client.get(key), 0.0)]
    return out


def _events(n: int = 200, seed: int = 7) -> list[tuple[str, str, int, float]]:
    rng = random.Random(seed)
    step, out = 1, []
    for _ in range(n):
        step += rng.choice([0, 0, 1, 3])
        out.append(
            (f"C{rng.randint(1, 6)}", f"M{rng.randint(1, 4)}", step, round(rng.uniform(1, 9e4), 2))
        )
    return out


# --- store --------------------------------------------------------------------------------


def test_implements_async_backend_protocol():
    store = AsyncRedisVelocityStore(fakeredis.FakeAsyncRedis())
    assert isinstance(store, AsyncVelocityBackend)
    assert inspect.iscoroutinefunction(store.snapshot_and_record)
    assert inspect.iscoroutinefunction(store.snapshot)


def test_validates_like_sync_store():
    with pytest.raises(ValueError, match="atomic_mode"):
        AsyncRedisVelocityStore(fakeredis.FakeAsyncRedis(), atomic_mode="nope")
    with pytest.raises(ValueError, match="window_steps"):
        AsyncRedisVelocityStore(fakeredis.FakeAsyncRedis(), window_steps=0)


def test_mirroring_copies_layout():
    sync = RedisVelocityStore(
        fakeredis.FakeRedis(),
        window_steps=5,
        max_events_per_key=9,
        key_prefix="x:v",
        ttl_seconds=60,
        max_atomic_retries=3,
        atomic_mode="watch",
    )
    mirror = AsyncRedisVelocityStore.mirroring(sync, fakeredis.FakeAsyncRedis())
    assert mirror.layout_kwargs() == sync.layout_kwargs()


def test_from_url_builds_asyncio_client():
    from redis import asyncio as aioredis

    store = AsyncRedisVelocityStore.from_url("redis://localhost:6379/0", window_steps=3)
    assert isinstance(store.client, aioredis.Redis)
    assert store.window_steps == 3


@pytest.mark.parametrize("mode", MODES)
def test_parity_with_sync_store_byte_identical(mode):
    """Same event stream through each client on separate servers: same snapshots, same keys."""
    sync_server, async_server = fakeredis.FakeServer(), fakeredis.FakeServer()
    kwargs = {"window_steps": 6, "max_events_per_key": 4, "ttl_seconds": 3600, "atomic_mode": mode}
    sync = RedisVelocityStore(fakeredis.FakeRedis(server=sync_server), **kwargs)
    astore = AsyncRedisVelocityStore(fakeredis.FakeAsyncRedis(server=async_server), **kwargs)
    events = _events()

    async def run() -> list:
        return [await astore.snapshot_and_record(*e) for e in events]

    expected = [sync.snapshot_and_record(*e) for e in events]
    assert asyncio.run(run()) == expected
    assert _dump(fakeredis.FakeRedis(server=async_server)) == _dump(
        fakeredis.FakeRedis(server=sync_server)
    )


@pytest.mark.parametrize("mode", MODES)
def test_interleaved_clients_share_state(mode):
    """Alternating sync/async writes on one Redis == all-sync writes on another."""
    shared, reference = fakeredis.FakeServer(), fakeredis.FakeServer()
    sync, astore = _pair(shared, window_steps=6, atomic_mode=mode)
    ref = RedisVelocityStore(fakeredis.FakeRedis(server=reference), window_steps=6)
    events = _events(120, seed=11)

    async def run() -> list:
        out = []
        for i, e in enumerate(events):
            if i % 2:
                out.append(await astore.snapshot_and_record(*e))
            else:
                out.append(sync.snapshot_and_record(*e))
        return out

    assert asyncio.run(run()) == [ref.snapshot_and_record(*e) for e in events]


def test_snapshot_and_record_excludes_current_and_future():
    _, astore = _pair(fakeredis.FakeServer(), window_steps=5)

    async def run():
        first = await astore.snapshot_and_record("A", "B", 10, 100.0)
        await astore.record("A", "B", 12, 7.0)  # a later event
        at_10 = await astore.snapshot("A", "B", 10)
        at_15 = await astore.snapshot("A", "B", 15)  # window (10, 15]: step 10 is out
        return first, at_10, at_15

    first, at_10, at_15 = asyncio.run(run())
    assert first.orig_txn_count == 0
    assert (at_10.orig_txn_count, at_10.orig_amount_sum) == (1, 100.0)
    assert (at_15.orig_txn_count, at_15.dest_inbound_sum) == (1, 7.0)


@pytest.mark.parametrize("mode", MODES)
def test_concurrent_burst_is_atomic(mode):
    """N concurrent events on one account each see a distinct prior count 0..N-1."""
    sync, astore = _pair(fakeredis.FakeServer(), atomic_mode=mode, max_atomic_retries=64)
    n = 40

    async def run():
        return await asyncio.gather(
            *(astore.snapshot_and_record("HOT", f"M{i}", 1, 1.0) for i in range(n))
        )

    counts = sorted(s.orig_txn_count for s in asyncio.run(run()))
    assert counts == list(range(n))
    assert sync.snapshot("HOT", "none", 1).orig_txn_count == n


class _FlakyPipeline:
    """Wraps an async pipeline; ``execute`` raises WatchError the first ``fail`` times."""

    failures = 0

    def __init__(self, inner: Any, fail: int) -> None:
        self._inner, self._fail = inner, fail

    async def __aenter__(self):
        await self._inner.__aenter__()
        return self

    async def __aexit__(self, *exc: Any):
        return await self._inner.__aexit__(*exc)

    async def execute(self):
        if _FlakyPipeline.failures < self._fail:
            _FlakyPipeline.failures += 1
            await self._inner.reset()
            raise WatchError("injected")
        return await self._inner.execute()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _flaky(store: AsyncRedisVelocityStore, fail: int) -> None:
    _FlakyPipeline.failures = 0
    real = store.client.pipeline

    def pipeline(transaction: bool = True):
        return _FlakyPipeline(real(transaction=transaction), fail)

    store.client.pipeline = pipeline  # type: ignore[method-assign]


def test_watch_retries_after_contention():
    _, astore = _pair(fakeredis.FakeServer(), atomic_mode="watch", max_atomic_retries=4)
    _flaky(astore, fail=2)
    snap = asyncio.run(astore.snapshot_and_record("A", "B", 1, 5.0))
    assert snap.orig_txn_count == 0
    assert astore.contention_retries == 2
    assert asyncio.run(astore.snapshot("A", "B", 1)).orig_txn_count == 1


def test_watch_gives_up_after_max_retries():
    _, astore = _pair(fakeredis.FakeServer(), atomic_mode="watch", max_atomic_retries=3)
    _flaky(astore, fail=10)
    with pytest.raises(VelocityContentionError):
        asyncio.run(astore.snapshot_and_record("A", "B", 1, 5.0))
    assert astore.contention_retries == 3


def test_reset_key_count_and_ping_respect_namespace():
    server = fakeredis.FakeServer()
    _, astore = _pair(server)
    other = fakeredis.FakeRedis(server=server)
    other.set("unrelated", "1")

    async def run():
        await astore.ping()
        await astore.snapshot_and_record("A", "B", 1, 1.0)
        await astore.snapshot_and_record("C", "B", 1, 1.0)
        before = await astore.key_count()
        await astore.reset()
        after = await astore.key_count()
        await astore.aclose()
        return before, after

    assert asyncio.run(run()) == (3, 0)  # orig:A, orig:C, dest:B (seq key excluded)
    assert other.get("unrelated") == b"1"


# --- engine -------------------------------------------------------------------------------


def _strip(result):
    return result.model_copy(update={"latency_ms": 0.0})


def test_engine_async_path_matches_sync_path():
    settings = Settings(velocity_backend="redis")
    sync_engine = RiskEngine(
        settings, store=RedisVelocityStore(fakeredis.FakeRedis(server=fakeredis.FakeServer()))
    )
    server = fakeredis.FakeServer()
    async_engine = RiskEngine(
        settings, store=RedisVelocityStore(fakeredis.FakeRedis(server=server))
    )
    astore = AsyncRedisVelocityStore.mirroring(
        async_engine.store,  # type: ignore[arg-type]
        fakeredis.FakeAsyncRedis(server=server),
    )
    txns = [fraud_txn(step=1)] + [
        make_txn(step=1 + i // 3, amount=1000.0 * (i + 1)) for i in range(12)
    ]
    txns.append(fraud_txn(step=5))

    async def run():
        scored = [await async_engine.score_detailed_async(t, astore) for t in txns]
        what_if = await async_engine.score_detailed_async(txns[0], astore, update_state=False)
        return scored, what_if

    scored, what_if = asyncio.run(run())
    for t, a in zip(txns, scored, strict=True):
        s = sync_engine.score_detailed(t)
        assert _strip(a.result) == _strip(s.result)
        assert a.features == s.features
    assert _strip(what_if.result) == _strip(sync_engine.score_detailed(txns[0], False).result)


# --- execution mode -----------------------------------------------------------------------


def test_settings_accept_async():
    assert Settings(score_execution="async").score_execution == "async"


def test_resolve_async_requires_redis_velocity():
    with pytest.raises(ValueError, match="FRE_VELOCITY_BACKEND=redis"):
        resolve_score_execution("async", VelocityStore(), None)


def test_resolve_async_rejects_blocking_idempotency():
    store = RedisVelocityStore(fakeredis.FakeRedis())
    with pytest.raises(ValueError, match="idempotency"):
        resolve_score_execution("async", store, object())  # type: ignore[arg-type]


def test_resolve_async_ok_with_memory_or_no_idempotency():
    store = RedisVelocityStore(fakeredis.FakeRedis())
    assert resolve_score_execution("async", store, None) is ScoreExecution.ASYNC
    assert resolve_score_execution("async", store, IdempotencyCache(8)) is ScoreExecution.ASYNC


def test_auto_never_picks_async():
    store = RedisVelocityStore(fakeredis.FakeRedis())
    assert resolve_score_execution("auto", store, None) is ScoreExecution.THREADPOOL


# --- API ----------------------------------------------------------------------------------


class _NoThreadEngine(RiskEngine):
    """Fails if /v1/score falls back to the blocking sync path."""

    def score_detailed(self, txn, update_state=True):
        raise AssertionError("sync scoring path used in async mode")


def _async_app(engine_cls=RiskEngine, **settings_kw):
    server = fakeredis.FakeServer()
    settings = Settings(velocity_backend="redis", score_execution="async", **settings_kw)
    sync = RedisVelocityStore(fakeredis.FakeRedis(server=server))
    engine = engine_cls(settings, store=sync)
    astore = AsyncRedisVelocityStore.mirroring(sync, fakeredis.FakeAsyncRedis(server=server))
    return create_app(settings, engine=engine, async_velocity=astore), sync


def test_api_async_mode_scores_on_shared_state():
    app, sync = _async_app(_NoThreadEngine)
    with TestClient(app) as client:
        assert client.get("/ready").json()["score_execution"] == "async"
        for i in range(3):
            r = client.post("/v1/score", json=make_txn(step=1, transaction_id=f"t{i}"))
            assert r.status_code == 200, r.text
    # Recorded through the async client, visible to the sync one (same keys).
    assert sync.snapshot("C100000001", "nobody", 1).orig_txn_count == 3


def test_api_async_mode_idempotent_replay_and_conflict():
    app, sync = _async_app()
    with TestClient(app) as client:
        txn = make_txn(step=1, transaction_id="dup")
        first = client.post("/v1/score", json=txn)
        again = client.post("/v1/score", json=txn)
        assert again.headers.get("x-idempotent-replay") == "true"
        assert again.json() == first.json()
        changed = client.post("/v1/score", json={**txn, "amount": txn["amount"] + 1})
        assert changed.status_code == 409
        no_id = make_txn(step=1)
        no_id.pop("transaction_id", None)
        assert client.post("/v1/score", json=no_id).status_code == 200
    assert sync.snapshot("C100000001", "nobody", 1).orig_txn_count == 2  # replay not re-recorded


def test_api_async_mode_without_idempotency():
    app, sync = _async_app(idempotency_capacity=0)
    with TestClient(app) as client:
        txn = make_txn(step=1, transaction_id="same")
        assert client.post("/v1/score", json=txn).status_code == 200
        assert client.post("/v1/score", json=txn).status_code == 200
    assert sync.snapshot("C100000001", "nobody", 1).orig_txn_count == 2


def test_api_async_mode_waits_for_in_flight_duplicate_off_loop():
    """A duplicate id still in flight is claimed in the worker pool, then replays."""
    app, _ = _async_app()
    with TestClient(app) as client:
        cache: IdempotencyCache = app.state.idempotency
        txn = make_txn(step=1, transaction_id="inflight")
        fp = fingerprint(Transaction(**txn).model_dump())
        cache.claim(txn["transaction_id"], fp)  # another request is "scoring" it
        original = client.app.state.engine.score(Transaction(**txn), update_state=False)

        threading.Timer(0.2, cache.complete, args=(txn["transaction_id"], original)).start()
        r = client.post("/v1/score", json=txn)
        assert r.status_code == 200
        assert r.headers.get("x-idempotent-replay") == "true"


def test_api_async_mode_releases_claim_on_failure():
    class Boom(RiskEngine):
        fail = True

        async def score_detailed_async(self, txn, store, update_state=True):
            if Boom.fail:
                Boom.fail = False
                raise RuntimeError("boom")
            return await super().score_detailed_async(txn, store, update_state)

    app, _ = _async_app(Boom)
    with TestClient(app, raise_server_exceptions=False) as client:
        txn = make_txn(step=1, transaction_id="retry-me")
        assert client.post("/v1/score", json=txn).status_code == 500
        assert client.post("/v1/score", json=txn).status_code == 200


def test_api_async_mode_builds_client_from_url(monkeypatch):
    """Without an injected client the app builds one from FRE_REDIS_URL and closes it."""
    server = fakeredis.FakeServer()
    built: list[AsyncRedisVelocityStore] = []

    def from_url(url, **kwargs):
        store = AsyncRedisVelocityStore(fakeredis.FakeAsyncRedis(server=server), **kwargs)
        built.append(store)
        return store

    monkeypatch.setattr(AsyncRedisVelocityStore, "from_url", staticmethod(from_url))
    settings = Settings(velocity_backend="redis", score_execution="async", redis_key_prefix="k:v")
    sync = RedisVelocityStore(fakeredis.FakeRedis(server=server), key_prefix="k:v")
    app = create_app(settings, engine=RiskEngine(settings, store=sync))
    with TestClient(app) as client:
        assert client.post("/v1/score", json=make_txn(step=1)).status_code == 200
    assert len(built) == 1 and built[0].key_prefix == "k:v"
    assert sync.snapshot("C100000001", "nobody", 1).orig_txn_count == 1


def test_api_async_mode_fails_fast_without_redis():
    settings = Settings(score_execution="async")
    with (
        pytest.raises(ValueError, match="FRE_VELOCITY_BACKEND=redis"),
        TestClient(create_app(settings, engine=RiskEngine(settings, store=VelocityStore()))),
    ):
        pass
