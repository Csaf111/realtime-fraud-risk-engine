"""Async (``redis.asyncio``) client for the shared Redis idempotency store.

:class:`AsyncRedisIdempotencyStore` is the event-loop counterpart of
:class:`~fraud_engine.idempotency_redis.RedisIdempotencyStore`. Both inherit
:class:`~fraud_engine.idempotency_redis.RedisIdempotencyLayout`: the same key per id, the
same JSON entry (``fp`` / ``token`` / ``result``), the same ``SET NX PX`` lease, the same
token compare-and-set on complete/release and the same TTL retention. So a retry claimed by
the async client on one replica replays on a replica (or endpoint) using the blocking
client, and vice versa.

Why: with ``FRE_SCORE_EXECUTION=async`` the velocity round trip of ``POST /v1/score`` is
awaited on the event loop, but the blocking idempotency client would still need a worker
thread for its claim and completion. With this client the whole request (claim, velocity
snapshot-and-record, completion) is awaited on the loop, so ``async`` also covers
``FRE_IDEMPOTENCY_BACKEND=redis``.

Differences from the blocking client are only *how it waits*: a concurrent duplicate polls
with ``asyncio.sleep`` (the loop keeps serving other requests) instead of ``time.sleep``.
Conflicts (409), wait timeouts (503), lease takeover and ``fre_idempotency_*`` counters are
identical; built with :meth:`AsyncRedisIdempotencyStore.mirroring`, the async client shares
the blocking client's counters so ``/metrics`` reports one total per replica.

Leakage: unchanged. The id is only a deduplication key; no feature, rule or model input
reads it, and a replayed result was computed from the point-in-time state of the original
request.

``redis`` stays an optional extra, imported only by
:meth:`AsyncRedisIdempotencyStore.from_url` and the ``WATCH`` path.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from .idempotency import Lookup
from .idempotency_redis import _CAS_ATTEMPTS, RedisIdempotencyLayout
from .schemas import RiskResult

__all__ = ["AsyncRedisIdempotencyStore"]


class AsyncRedisIdempotencyStore(RedisIdempotencyLayout):
    """Shared idempotency store over a ``redis.asyncio.Redis``-compatible client.

    Constructor arguments: see :class:`~fraud_engine.idempotency_redis.RedisIdempotencyLayout`
    (``fakeredis.FakeAsyncRedis`` works in tests).
    """

    @classmethod
    def from_url(cls, url: str, **kwargs: Any) -> AsyncRedisIdempotencyStore:
        try:
            from redis import asyncio as aioredis
        except ImportError as exc:  # pragma: no cover - exercised only without the extra
            raise RuntimeError(
                "FRE_SCORE_EXECUTION=async with FRE_IDEMPOTENCY_BACKEND=redis requires the "
                "'redis' extra: pip install \"realtime-fraud-risk-engine[redis]\""
            ) from exc
        return cls(aioredis.Redis.from_url(url), **kwargs)

    @classmethod
    def mirroring(cls, store: RedisIdempotencyLayout, client: Any) -> AsyncRedisIdempotencyStore:
        """An async store with exactly the layout, timing and counters of ``store`` (e.g. the
        blocking store the app already uses), so both clients address the same entries."""
        return cls(client, **store.layout_kwargs())

    async def ping(self) -> None:
        """Round-trip to Redis; raises if it is unreachable."""
        await self.client.ping()

    async def aclose(self) -> None:
        """Close the client's connection pool (call on application shutdown)."""
        close = getattr(self.client, "aclose", None) or self.client.close
        await close()

    async def claim(self, transaction_id: str, payload_fingerprint: str) -> Lookup:
        """Claim an unseen id across all replicas, or return the stored result.

        Same contract as :meth:`~fraud_engine.idempotency_redis.RedisIdempotencyStore.claim`;
        a concurrent duplicate waits with ``asyncio.sleep``, never blocking the loop.
        """
        key = self._key(transaction_id)
        deadline = time.monotonic() + self.wait_timeout_s
        while True:
            token, pending = self._pending(payload_fingerprint)
            if await self.client.set(key, pending, nx=True, px=self._lease_ms):
                return self._claimed(transaction_id, token, payload_fingerprint)
            raw = await self.client.get(key)
            lookup = self._inspect(transaction_id, payload_fingerprint, raw)
            if lookup is not None:
                return lookup
            if time.monotonic() >= deadline:
                raise self._timeout(transaction_id)
            await asyncio.sleep(self.poll_interval_s)

    async def _compare_and_set(self, transaction_id: str, result: RiskResult | None) -> None:
        """Write ``result`` (or delete, if ``None``) only while we still own the claim."""
        from redis.exceptions import WatchError

        claim = self._pop_claim(transaction_id)
        if claim is None:
            return
        token, fp = claim
        key = self._key(transaction_id)
        for _ in range(_CAS_ATTEMPTS):
            async with self.client.pipeline(transaction=True) as pipe:
                try:
                    await pipe.watch(key)
                    action, value = self._plan(await pipe.get(key), token, fp, result)
                    if action == "skip":
                        return
                    pipe.multi()
                    if action == "delete":
                        pipe.delete(key)
                    else:
                        pipe.set(key, value, ex=self.ttl_seconds)
                    await pipe.execute()
                    return
                except WatchError:
                    continue
        self.counters.add("lease_lost")

    async def complete(self, transaction_id: str, result: RiskResult) -> None:
        """Store the result of an id this client claimed (kept for ``ttl_seconds``)."""
        await self._compare_and_set(transaction_id, result)

    async def release(self, transaction_id: str) -> None:
        """Drop this client's pending claim after a failure so a retry can score the id."""
        await self._compare_and_set(transaction_id, None)
