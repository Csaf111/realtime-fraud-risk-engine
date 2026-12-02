"""Single-round-trip Redis velocity update (Lua) vs the WATCH/MULTI path and in-memory store."""

from __future__ import annotations

import random

import fakeredis
import pytest

from fraud_engine.config import Settings
from fraud_engine.state import VelocityStore, build_velocity_store
from fraud_engine.state_redis import RedisVelocityStore


@pytest.fixture
def server():
    return fakeredis.FakeServer()


def _stream(seed: int, n: int = 400) -> list[tuple[str, str, int, float]]:
    rng = random.Random(seed)
    accounts = [f"C{i}" for i in range(6)]
    step, events = 0, []
    for _ in range(n):
        step += rng.choice([0, 0, 1, 2, 5, 30])  # step-sorted, with window expiries
        events.append(
            (rng.choice(accounts), rng.choice(accounts), step, round(rng.uniform(1, 5e4), 2))
        )
    return events


def _dump(client, prefix: str) -> dict[bytes, list[tuple[bytes, float]]]:
    keys = sorted(k for k in client.scan_iter(match=f"{prefix}:*") if not k.endswith(b":seq"))
    return {k: client.zrange(k, 0, -1, withscores=True) for k in keys}


def test_lua_is_the_default_mode():
    assert RedisVelocityStore(fakeredis.FakeRedis()).atomic_mode == "lua"


def test_lua_parity_with_in_memory_store(server):
    """Same event stream -> identical pre-event snapshots, so online/offline features match."""
    lua = RedisVelocityStore(fakeredis.FakeRedis(server=server), window_steps=24)
    mem = VelocityStore(window_steps=24)
    for orig, dest, step, amount in _stream(seed=11):
        assert lua.snapshot_and_record(orig, dest, step, amount) == mem.snapshot_and_record(
            orig, dest, step, amount
        )
    assert lua.contention_retries == 0


def test_lua_snapshot_excludes_current_and_future_events(server):
    s = RedisVelocityStore(fakeredis.FakeRedis(server=server), window_steps=5)
    first = s.snapshot_and_record("A", "M", 10, 100.0)
    assert first.orig_txn_count == 0 and first.dest_inbound_count == 0
    s.snapshot_and_record("A", "M", 12, 50.0)
    # An earlier-step query never sees the later events.
    assert s.snapshot("A", "M", 9).orig_txn_count == 0
    # Outside the window (step - 5 is exclusive): the step-10 event has expired.
    assert s.snapshot("A", "M", 15).orig_amount_sum == 50.0


@pytest.mark.parametrize(
    ("kwargs", "check_ttl"),
    [({}, False), ({"max_events_per_key": 3, "ttl_seconds": 600}, True)],
)
def test_lua_and_watch_write_identical_state(kwargs, check_ttl):
    """Byte-identical members, scores and pruning, so mixed-mode replicas can share keys."""
    lua_client, watch_client = fakeredis.FakeRedis(), fakeredis.FakeRedis()
    lua = RedisVelocityStore(lua_client, atomic_mode="lua", **kwargs)
    watch = RedisVelocityStore(watch_client, atomic_mode="watch", **kwargs)
    for orig, dest, step, amount in _stream(seed=3, n=200):
        assert lua.snapshot_and_record(orig, dest, step, amount) == watch.snapshot_and_record(
            orig, dest, step, amount
        )
    assert _dump(lua_client, lua.key_prefix) == _dump(watch_client, watch.key_prefix)
    assert lua_client.get(lua._seq_key) == watch_client.get(watch._seq_key)
    if check_ttl:
        for key in _dump(lua_client, lua.key_prefix):
            assert 0 < lua_client.ttl(key) <= 600
    else:
        for key in _dump(lua_client, lua.key_prefix):
            assert lua_client.ttl(key) == -1


def test_mixed_mode_replicas_share_keys(server):
    """A rolling deploy (one replica on lua, one on watch) still sees one history."""
    a = RedisVelocityStore(fakeredis.FakeRedis(server=server), atomic_mode="lua")
    b = RedisVelocityStore(fakeredis.FakeRedis(server=server), atomic_mode="watch")
    a.snapshot_and_record("A", "M", 1, 10.0)
    snap = b.snapshot_and_record("A", "M", 1, 5.0)
    assert (snap.orig_txn_count, snap.orig_amount_sum) == (1, 10.0)
    snap = a.snapshot_and_record("A", "M", 2, 1.0)
    assert (snap.orig_txn_count, snap.orig_amount_sum) == (2, 15.0)


def test_lua_uses_one_round_trip_and_no_transaction(server):
    client = fakeredis.FakeRedis(server=server)
    store = RedisVelocityStore(client)
    calls: list[str] = []
    real_execute = client.execute_command

    def execute_command(*args, **kwargs):
        calls.append(str(args[0]).upper())
        return real_execute(*args, **kwargs)

    def no_pipeline(*args, **kwargs):  # the WATCH path would need one
        raise AssertionError("lua mode must not open a pipeline")

    client.execute_command = execute_command  # type: ignore[method-assign]
    client.pipeline = no_pipeline  # type: ignore[method-assign]
    store.snapshot_and_record("A", "M", 1, 10.0)  # first call may also SCRIPT LOAD
    calls.clear()
    store.snapshot_and_record("A", "M", 2, 10.0)
    assert calls == ["EVALSHA"]


def test_lua_recovers_from_script_flush(server):
    """After a failover or SCRIPT FLUSH the server answers NOSCRIPT; redis-py re-loads it."""
    client = fakeredis.FakeRedis(server=server)
    store = RedisVelocityStore(client)
    store.snapshot_and_record("A", "M", 1, 10.0)
    client.script_flush()
    assert store.snapshot_and_record("A", "M", 1, 5.0).orig_txn_count == 1


def test_lua_with_decoded_responses(server):
    s = RedisVelocityStore(fakeredis.FakeRedis(server=server, decode_responses=True))
    s.snapshot_and_record("A", "M", 1, 12.5)
    snap = s.snapshot_and_record("B", "M", 1, 1.0)
    assert (snap.dest_inbound_count, snap.dest_inbound_sum) == (1, 12.5)


def test_rejects_unknown_atomic_mode():
    with pytest.raises(ValueError, match="atomic_mode"):
        RedisVelocityStore(fakeredis.FakeRedis(), atomic_mode="optimistic")


def test_settings_select_atomic_mode(monkeypatch):
    assert Settings().redis_velocity_atomic == "lua"
    with pytest.raises(ValueError, match="redis_velocity_atomic"):
        Settings(redis_velocity_atomic="multi")
    monkeypatch.setenv("FRE_REDIS_VELOCITY_ATOMIC", " WATCH ")
    settings = Settings.from_env()
    assert settings.redis_velocity_atomic == "watch"
    store = build_velocity_store(
        Settings(
            velocity_backend="redis",
            redis_url="redis://localhost:6399/0",
            redis_velocity_atomic="watch",
        )
    )
    assert isinstance(store, RedisVelocityStore)
    assert store.atomic_mode == "watch"
