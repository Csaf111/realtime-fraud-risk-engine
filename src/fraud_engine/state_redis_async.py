"""Async (``redis.asyncio``) client for the shared Redis velocity state.

:class:`AsyncRedisVelocityStore` is the event-loop counterpart of
:class:`~fraud_engine.state_redis.RedisVelocityStore`. It inherits the same
:class:`~fraud_engine.state_redis.RedisVelocityLayout` (keys, member format, pruning, Lua
script, ``WATCH`` write queue), so the two clients are interchangeable on the same Redis:
one replica (or one endpoint) can use the async client while another uses the blocking one
and they read and write exactly the same state.

Why: with the blocking client, every ``POST /v1/score`` must hop to Starlette's worker
pool so a Redis round trip never stalls the event loop (``FRE_SCORE_EXECUTION=threadpool``).
With this client the round trip is *awaited* on the loop instead
(``FRE_SCORE_EXECUTION=async``, see :mod:`fraud_engine.execution`): no thread hop, no
worker-pool capacity limit, and many in-flight Redis calls per process.

Semantics are unchanged: ``snapshot_and_record`` is atomic across replicas (one ``EVALSHA``
by default, or ``WATCH``/``MULTI`` with bounded retries), and a snapshot only reads events
with ``step - window_steps < ev_step <= step``, so a transaction never sees itself or a
later event. Leakage guarantees and online/offline parity are identical to the sync store.

``redis`` stays an optional extra, imported only by :meth:`AsyncRedisVelocityStore.from_url`
and the ``WATCH`` path.
"""

from __future__ import annotations

from typing import Any

from .state import VelocitySnapshot
from .state_redis import (
    _SNAPSHOT_AND_RECORD_LUA,
    RedisVelocityLayout,
    VelocityContentionError,
    snapshot_from_members,
)

__all__ = ["AsyncRedisVelocityStore"]


class AsyncRedisVelocityStore(RedisVelocityLayout):
    """Shared velocity store over a ``redis.asyncio.Redis``-compatible client.

    Constructor arguments: see :class:`~fraud_engine.state_redis.RedisVelocityLayout`
    (``fakeredis.FakeAsyncRedis`` works in tests).
    """

    @classmethod
    def from_url(cls, url: str, **kwargs: Any) -> AsyncRedisVelocityStore:
        try:
            from redis import asyncio as aioredis
        except ImportError as exc:  # pragma: no cover - exercised only without the extra
            raise RuntimeError(
                "FRE_SCORE_EXECUTION=async requires the 'redis' extra: "
                'pip install "realtime-fraud-risk-engine[redis]"'
            ) from exc
        return cls(aioredis.Redis.from_url(url), **kwargs)

    @classmethod
    def mirroring(cls, store: RedisVelocityLayout, client: Any) -> AsyncRedisVelocityStore:
        """An async store with exactly the key layout of ``store`` (e.g. the sync store the
        engine already uses), so both clients address the same state."""
        return cls(client, **store.layout_kwargs())

    async def ping(self) -> None:
        """Round-trip to Redis; raises if it is unreachable."""
        await self.client.ping()

    async def aclose(self) -> None:
        """Close the client's connection pool (call on application shutdown)."""
        close = getattr(self.client, "aclose", None) or self.client.close
        await close()

    async def snapshot(self, name_orig: str, name_dest: str, step: int) -> VelocitySnapshot:
        """Return activity strictly before the current event, within the window."""
        lower = step - self.window_steps  # exclusive
        pipe = self.client.pipeline(transaction=False)
        pipe.zrangebyscore(self._orig_key(name_orig), f"({lower}", step)
        pipe.zrangebyscore(self._dest_key(name_dest), f"({lower}", step)
        orig_members, dest_members = await pipe.execute()
        return snapshot_from_members(orig_members, dest_members)

    async def record(self, name_orig: str, name_dest: str, step: int, amount: float) -> None:
        seq = int(await self.client.incr(self._seq_key))
        pipe = self.client.pipeline(transaction=True)
        self._queue_record(pipe, name_orig, name_dest, step, amount, seq)
        await pipe.execute()

    async def snapshot_and_record(
        self, name_orig: str, name_dest: str, step: int, amount: float
    ) -> VelocitySnapshot:
        """Snapshot activity before this event, then record it, atomically across replicas.

        Same dispatch and result as
        :meth:`~fraud_engine.state_redis.RedisVelocityStore.snapshot_and_record`.
        """
        if self.atomic_mode == "lua":
            return await self._snapshot_and_record_lua(name_orig, name_dest, step, amount)
        return await self._snapshot_and_record_watch(name_orig, name_dest, step, amount)

    async def _snapshot_and_record_lua(
        self, name_orig: str, name_dest: str, step: int, amount: float
    ) -> VelocitySnapshot:
        if self._script is None:
            self._script = self.client.register_script(_SNAPSHOT_AND_RECORD_LUA)
        orig_members, dest_members = await self._script(
            keys=[self._orig_key(name_orig), self._dest_key(name_dest), self._seq_key],
            args=self._script_args(step, amount),
        )
        return snapshot_from_members(orig_members, dest_members)

    async def _snapshot_and_record_watch(
        self, name_orig: str, name_dest: str, step: int, amount: float
    ) -> VelocitySnapshot:
        from redis.exceptions import WatchError

        okey, dkey = self._orig_key(name_orig), self._dest_key(name_dest)
        lower = step - self.window_steps  # exclusive
        for _ in range(self.max_atomic_retries):
            async with self.client.pipeline(transaction=True) as pipe:
                try:
                    await pipe.watch(okey, dkey)
                    # In WATCH mode commands run immediately and return their results.
                    orig_members = await pipe.zrangebyscore(okey, f"({lower}", step)
                    dest_members = await pipe.zrangebyscore(dkey, f"({lower}", step)
                    seq = int(await pipe.incr(self._seq_key))  # unwatched: never aborts us
                    pipe.multi()
                    self._queue_record(pipe, name_orig, name_dest, step, amount, seq)
                    await pipe.execute()
                except WatchError:
                    self.contention_retries += 1
                    continue
            return snapshot_from_members(orig_members, dest_members)
        raise VelocityContentionError(
            f"velocity update for {name_orig!r}/{name_dest!r} lost "
            f"{self.max_atomic_retries} optimistic-transaction races in a row"
        )

    async def _keys(self) -> list[Any]:
        return [k async for k in self.client.scan_iter(match=self._scan_pattern, count=500)]

    async def reset(self) -> None:
        """Delete every key under ``key_prefix`` (never touches other namespaces)."""
        keys = await self._keys()
        for i in range(0, len(keys), 500):
            await self.client.delete(*keys[i : i + 500])

    async def key_count(self) -> int:
        """Number of tracked account keys (orig + dest), like ``len()`` on the sync store."""
        seq_key = self._seq_key
        return sum(
            1 for k in await self._keys() if (k.decode() if isinstance(k, bytes) else k) != seq_key
        )
