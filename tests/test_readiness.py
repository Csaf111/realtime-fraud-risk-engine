"""Readiness probe: ``/ready`` pings every shared backend (blocking and ``redis.asyncio``
clients), each bounded by ``FRE_READY_TIMEOUT_S``, and returns 503 when one is down."""

from __future__ import annotations

import asyncio
import threading
import time

import fakeredis
import pytest
import redis
from fastapi.testclient import TestClient

from fraud_engine.api import create_app
from fraud_engine.config import Settings
from fraud_engine.idempotency_redis import RedisIdempotencyStore
from fraud_engine.idempotency_redis_async import AsyncRedisIdempotencyStore
from fraud_engine.scoring import RiskEngine
from fraud_engine.state_redis import RedisVelocityStore
from fraud_engine.state_redis_async import AsyncRedisVelocityStore

from .conftest import make_txn


@pytest.fixture
def server():
    return fakeredis.FakeServer()


def _client(server, monkeypatch, *, velocity: str = "redis", idempotency: str = "redis"):
    settings = Settings(idempotency_backend=idempotency, velocity_backend=velocity)
    store = RedisVelocityStore(fakeredis.FakeRedis(server=server)) if velocity == "redis" else None
    monkeypatch.setattr(
        RedisIdempotencyStore,
        "from_url",
        classmethod(lambda cls, url, **kw: cls(fakeredis.FakeRedis(server=server), **kw)),
    )
    return TestClient(create_app(settings, engine=RiskEngine(settings, store=store)))


def test_in_memory_backends_report_no_dependencies(client):
    resp = client.get("/ready")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ready"
    assert "dependencies" not in body


def test_redis_backends_ready_when_reachable(server, monkeypatch):
    with _client(server, monkeypatch) as c:
        resp = c.get("/ready")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ready"
    assert body["dependencies"] == {"velocity_store": "ok", "idempotency_store": "ok"}


def test_redis_outage_makes_replica_not_ready(server, monkeypatch, caplog):
    with _client(server, monkeypatch) as c:
        server.connected = False
        resp = c.get("/ready")
        assert resp.status_code == 503
        body = resp.json()
        assert body["status"] == "not_ready"
        assert body["dependencies"] == {
            "velocity_store": "error: ConnectionError",
            "idempotency_store": "error: ConnectionError",
        }
        assert body["mode"] == "rules-only"  # the rest of the payload is still reported
        assert "Readiness check failed for velocity_store" in caplog.text

        # Recovery: once Redis is back the same replica is ready again, with no restart.
        server.connected = True
        assert c.get("/ready").status_code == 200
        assert c.post("/v1/score", json=make_txn(transaction_id="t1")).status_code == 200


def test_only_configured_redis_backends_are_checked(server, monkeypatch):
    with _client(server, monkeypatch, velocity="memory", idempotency="redis") as c:
        body = c.get("/ready").json()
    assert body["dependencies"] == {"idempotency_store": "ok"}

    with _client(server, monkeypatch, velocity="redis", idempotency="memory") as c:
        body = c.get("/ready").json()
    assert body["dependencies"] == {"velocity_store": "ok"}


def test_failure_detail_never_leaks_exception_text(monkeypatch):
    class Boom:
        def ping(self) -> None:
            raise RuntimeError("redis://:s3cret@internal-host:6379 refused")

    settings = Settings()
    engine = RiskEngine(settings)
    with TestClient(create_app(settings, engine=engine)) as c:
        c.app.state.idempotency = Boom()  # type: ignore[attr-defined]
        resp = c.get("/ready")
    assert resp.status_code == 503
    assert resp.json()["dependencies"] == {"idempotency_store": "error: RuntimeError"}
    assert "s3cret" not in resp.text and "internal-host" not in resp.text


def test_store_ping_round_trips(server):
    RedisVelocityStore(fakeredis.FakeRedis(server=server)).ping()
    RedisIdempotencyStore(fakeredis.FakeRedis(server=server)).ping()
    server.connected = False
    with pytest.raises(redis.exceptions.ConnectionError):
        RedisVelocityStore(fakeredis.FakeRedis(server=server)).ping()


# --- FRE_SCORE_EXECUTION=async: the redis.asyncio clients serving traffic are probed too ---


def _async_client(sync_server, async_server, monkeypatch, **settings_kw):
    """Async-mode replica whose blocking clients use ``sync_server`` and whose
    ``redis.asyncio`` clients use ``async_server`` (so either side can fail alone)."""
    settings = Settings(
        velocity_backend="redis",
        idempotency_backend="redis",
        score_execution="async",
        **settings_kw,
    )
    sync = RedisVelocityStore(fakeredis.FakeRedis(server=sync_server))
    monkeypatch.setattr(
        RedisIdempotencyStore,
        "from_url",
        classmethod(lambda cls, url, **kw: cls(fakeredis.FakeRedis(server=sync_server), **kw)),
    )
    app = create_app(
        settings,
        engine=RiskEngine(settings, store=sync),
        async_velocity=AsyncRedisVelocityStore.mirroring(
            sync, fakeredis.FakeAsyncRedis(server=async_server)
        ),
        async_idempotency=AsyncRedisIdempotencyStore(fakeredis.FakeAsyncRedis(server=async_server)),
    )
    return TestClient(app)


ALL_OK = {
    "velocity_store": "ok",
    "idempotency_store": "ok",
    "async_velocity_store": "ok",
    "async_idempotency_store": "ok",
}


def test_async_mode_probes_async_clients(server, monkeypatch):
    with _async_client(server, server, monkeypatch) as c:
        resp = c.get("/ready")
    assert resp.status_code == 200
    body = resp.json()
    assert body["score_execution"] == "async"
    assert body["dependencies"] == ALL_OK


def test_async_client_outage_alone_makes_replica_not_ready(monkeypatch, caplog):
    sync_server, async_server = fakeredis.FakeServer(), fakeredis.FakeServer()
    with _async_client(sync_server, async_server, monkeypatch) as c:
        async_server.connected = False
        resp = c.get("/ready")
        assert resp.status_code == 503
        assert resp.json()["dependencies"] == {
            "velocity_store": "ok",
            "idempotency_store": "ok",
            "async_velocity_store": "error: ConnectionError",
            "async_idempotency_store": "error: ConnectionError",
        }
        assert "Readiness check failed for async_velocity_store" in caplog.text

        async_server.connected = True
        assert c.get("/ready").json()["dependencies"] == ALL_OK


def test_non_async_modes_have_no_async_dependencies(server, monkeypatch):
    with _client(server, monkeypatch) as c:
        assert c.app.state.async_velocity is None  # type: ignore[attr-defined]
        deps = c.get("/ready").json()["dependencies"]
    assert set(deps) == {"velocity_store", "idempotency_store"}


# --- FRE_READY_TIMEOUT_S: a hung backend can't hang the probe --------------------------


class _HangingSync:
    def __init__(self) -> None:
        self.release = threading.Event()

    def ping(self) -> None:
        self.release.wait(5)


class _HangingAsync:
    async def ping(self) -> None:
        await asyncio.sleep(5)


def test_hung_backends_time_out(caplog):
    settings = Settings(ready_timeout_s=0.05)
    hanging = _HangingSync()
    with TestClient(create_app(settings, engine=RiskEngine(settings))) as c:
        c.app.state.idempotency = hanging  # type: ignore[attr-defined]
        c.app.state.async_velocity = _HangingAsync()  # type: ignore[attr-defined]
        start = time.perf_counter()
        resp = c.get("/ready")
        elapsed = time.perf_counter() - start
        hanging.release.set()
    assert resp.status_code == 503
    assert resp.json()["dependencies"] == {
        "idempotency_store": "error: TimeoutError",
        "async_velocity_store": "error: TimeoutError",
    }
    # Both pings ran concurrently and were cut at the timeout, well before 5 s.
    assert elapsed < 2.0
    assert "Readiness check failed for idempotency_store" in caplog.text


def test_pings_run_concurrently():
    """Two slow-but-healthy backends cost one ping's latency, not the sum."""

    class Slow:
        async def ping(self) -> None:
            await asyncio.sleep(0.4)

    settings = Settings(ready_timeout_s=1.5)
    with TestClient(create_app(settings, engine=RiskEngine(settings))) as c:
        c.app.state.async_velocity = Slow()  # type: ignore[attr-defined]
        c.app.state.async_idempotency = Slow()  # type: ignore[attr-defined]
        start = time.perf_counter()
        resp = c.get("/ready")
        elapsed = time.perf_counter() - start
    assert resp.status_code == 200
    assert elapsed < 0.75  # sequential pings would take >= 0.8 s
    assert set(resp.json()["dependencies"].values()) == {"ok"}


def test_ready_timeout_default_and_env(monkeypatch):
    assert Settings().ready_timeout_s == 2.0
    monkeypatch.setenv("FRE_READY_TIMEOUT_S", "0.25")
    assert Settings.from_env().ready_timeout_s == 0.25


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_ready_timeout_must_be_positive_and_finite(bad):
    with pytest.raises(ValueError, match="ready_timeout_s"):
        Settings(ready_timeout_s=bad)
