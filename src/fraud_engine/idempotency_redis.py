"""Redis-backed idempotency store, so a retry that lands on *another* replica also replays.

:class:`~fraud_engine.idempotency.IdempotencyCache` is per process. Behind a load balancer
a retried request often reaches a different replica than the original, which then scores
it again and, with the shared Redis velocity backend, records it in velocity a second time:
exactly the inflation idempotency exists to prevent. :class:`RedisIdempotencyStore`
implements the same :class:`~fraud_engine.idempotency.IdempotencyBackend` interface on top
of one Redis string per id::

    <prefix>:<transaction_id>   {"fp": <payload sha256>, "token": <claim token>,
                                 "result": null | <RiskResult JSON>}

* **Claim**: ``SET key <pending> NX PX lease``. Exactly one request across all replicas
  wins and scores the id. The claim is a *lease* (``lease_seconds``), so a replica that
  dies mid-request can't wedge an id forever: once the lease expires another request can
  claim it and score it.
* **Replay / conflict**: a losing request ``GET``s the entry. Same fingerprint with a
  result: the stored result is returned unchanged. Different fingerprint: rejected (409).
  Same fingerprint still pending: poll every ``poll_interval_s`` until the claimant
  completes or releases, or ``wait_timeout_s`` passes (503 + ``Retry-After``).
* **Complete / release** are compare-and-set on the claim token (``WATCH``/``MULTI``), so
  a claimant whose lease expired and was taken over never overwrites or deletes the new
  claimant's entry. That case is counted in ``fre_idempotency_lease_lost_total``.
* **Retention**: completed results expire after ``ttl_seconds`` (wall clock) instead of
  the in-memory store's capacity bound. An expired id is scored again if replayed, which
  is the pre-existing behaviour, never worse.

Leakage: unchanged. The id is only a deduplication key; no feature, rule or model input
reads it, and a replayed result was computed from the point-in-time state of the original
request.

The key layout, entry format, validation, counters and compare-and-set decisions live in
:class:`RedisIdempotencyLayout`, shared with the event-loop client
:class:`~fraud_engine.idempotency_redis_async.AsyncRedisIdempotencyStore`
(``FRE_SCORE_EXECUTION=async``), so the blocking and async clients read and write exactly the
same entries and can interleave on one Redis.

``redis`` is the same optional extra as the Redis velocity store and is imported only by
:meth:`RedisIdempotencyStore.from_url` (and the ``WATCH`` path), so the default serving
image stays slim.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

from .idempotency import IdempotencyConflictError, Lookup, LookupStatus
from .schemas import RiskResult

__all__ = ["IdempotencyCounters", "RedisIdempotencyLayout", "RedisIdempotencyStore"]

_CAS_ATTEMPTS = 8


def _decode(raw: Any) -> dict[str, Any]:
    text = raw.decode() if isinstance(raw, bytes) else str(raw)
    entry = json.loads(text)
    if not isinstance(entry, dict) or not isinstance(entry.get("fp"), str):
        raise ValueError("malformed idempotency entry in Redis")
    return entry


@dataclass
class IdempotencyCounters:
    """Per-replica counters, shareable between the blocking and async clients of one
    replica so ``/metrics`` reports a single total."""

    replays: int = 0
    conflicts: int = 0
    lease_lost: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def add(self, name: Literal["replays", "conflicts", "lease_lost"]) -> None:
        with self.lock:
            setattr(self, name, getattr(self, name) + 1)


CasPlan = tuple[Literal["skip", "delete", "set"], str | None]


class RedisIdempotencyLayout:
    """Key layout, entry format, validation, counters and claim/CAS decisions shared by the
    blocking :class:`RedisIdempotencyStore` and the async client.

    Args:
        client: a ``redis.Redis``-compatible client (``fakeredis`` works in tests), or a
            ``redis.asyncio`` one for the async subclass.
        ttl_seconds: how long a completed result is kept for replay.
        key_prefix: namespace for every key written by this store.
        lease_seconds: how long a claim stays valid while its request is being scored.
        wait_timeout_s: how long a concurrent duplicate waits for the claimant.
        poll_interval_s: how often a waiting duplicate re-reads the entry.
        counters: share counters with another client of the same replica (default: own).
    """

    def __init__(
        self,
        client: Any,
        ttl_seconds: int = 86_400,
        key_prefix: str = "fre:idempotency",
        lease_seconds: float = 30.0,
        wait_timeout_s: float = 5.0,
        poll_interval_s: float = 0.01,
        counters: IdempotencyCounters | None = None,
    ) -> None:
        if ttl_seconds < 1:
            raise ValueError("ttl_seconds must be >= 1")
        if not key_prefix:
            raise ValueError("key_prefix must be non-empty")
        if lease_seconds <= 0:
            raise ValueError("lease_seconds must be > 0")
        if wait_timeout_s <= 0:
            raise ValueError("wait_timeout_s must be > 0")
        if not 0 < poll_interval_s <= wait_timeout_s:
            raise ValueError("poll_interval_s must be > 0 and <= wait_timeout_s")
        self.client = client
        self.ttl_seconds = ttl_seconds
        self.key_prefix = key_prefix
        self.lease_seconds = lease_seconds
        self.wait_timeout_s = wait_timeout_s
        self.poll_interval_s = poll_interval_s
        self.counters = counters if counters is not None else IdempotencyCounters()
        # Claims held by *this* client: transaction_id -> (token, fingerprint).
        self._claims: dict[str, tuple[str, str]] = {}
        self._lock = threading.Lock()

    def layout_kwargs(self) -> dict[str, Any]:
        """Constructor kwargs that reproduce this store's layout and timing on another
        client (counters included, so both clients feed one set of metrics)."""
        return {
            "ttl_seconds": self.ttl_seconds,
            "key_prefix": self.key_prefix,
            "lease_seconds": self.lease_seconds,
            "wait_timeout_s": self.wait_timeout_s,
            "poll_interval_s": self.poll_interval_s,
            "counters": self.counters,
        }

    @property
    def replays(self) -> int:
        return self.counters.replays

    @property
    def conflicts(self) -> int:
        return self.counters.conflicts

    @property
    def lease_lost(self) -> int:
        return self.counters.lease_lost

    def _key(self, transaction_id: str) -> str:
        return f"{self.key_prefix}:{transaction_id}"

    @property
    def _lease_ms(self) -> int:
        return max(1, int(self.lease_seconds * 1000))

    @staticmethod
    def _pending(payload_fingerprint: str) -> tuple[str, str]:
        """A fresh claim token and the pending entry that carries it."""
        token = uuid.uuid4().hex
        return token, json.dumps({"fp": payload_fingerprint, "token": token, "result": None})

    def _claimed(self, transaction_id: str, token: str, payload_fingerprint: str) -> Lookup:
        with self._lock:
            self._claims[transaction_id] = (token, payload_fingerprint)
        return Lookup(LookupStatus.CLAIMED)

    def _inspect(self, transaction_id: str, payload_fingerprint: str, raw: Any) -> Lookup | None:
        """Classify an entry another request holds: a replay :class:`Lookup`, ``None`` while
        it is still pending (or already gone), or :class:`IdempotencyConflictError`."""
        if raw is None:
            return None
        entry = _decode(raw)
        if entry["fp"] != payload_fingerprint:
            self.counters.add("conflicts")
            raise IdempotencyConflictError(transaction_id)
        if entry.get("result") is None:
            return None
        self.counters.add("replays")
        return Lookup(LookupStatus.REPLAY, RiskResult.model_validate(entry["result"]))

    @staticmethod
    def _timeout(transaction_id: str) -> TimeoutError:
        return TimeoutError(
            f"transaction_id {transaction_id!r} is still being scored by another request"
        )

    def _pop_claim(self, transaction_id: str) -> tuple[str, str] | None:
        with self._lock:
            return self._claims.pop(transaction_id, None)

    def _plan(self, raw: Any, token: str, fp: str, result: RiskResult | None) -> CasPlan:
        """What a compare-and-set should do given the entry currently stored.

        Write ``result`` (or delete, if ``None``) only while we still own the claim. A
        result whose claim was taken over by another request is dropped and counted.
        """
        current = None if raw is None else _decode(raw)
        ours = current is not None and current.get("token") == token
        if result is None:
            # Expired or taken over: nothing of ours to release.
            return ("delete", None) if ours else ("skip", None)
        if current is not None and not ours:
            self.counters.add("lease_lost")
            return "skip", None
        done = {"fp": fp, "token": token, "result": result.model_dump(mode="json")}
        return "set", json.dumps(done)

    def render(self) -> list[str]:
        """Prometheus lines for ``/metrics`` (counters are per replica).

        No key-count gauge: counting Redis keys needs a ``SCAN``, too expensive per scrape;
        retention is bounded by ``ttl_seconds`` instead.
        """
        c = self.counters
        with c.lock:
            replays, conflicts, lost = c.replays, c.conflicts, c.lease_lost
        return [
            "# HELP fre_idempotent_replays_total Retried transaction_ids answered from the "
            "idempotency cache (not re-scored, velocity not re-recorded).",
            "# TYPE fre_idempotent_replays_total counter",
            f"fre_idempotent_replays_total {replays}",
            "# HELP fre_idempotency_conflicts_total transaction_ids reused with a different "
            "payload (rejected with 409).",
            "# TYPE fre_idempotency_conflicts_total counter",
            f"fre_idempotency_conflicts_total {conflicts}",
            "# HELP fre_idempotency_lease_lost_total Claims whose lease expired and was taken "
            "over before the result could be stored (raise the lease if this grows).",
            "# TYPE fre_idempotency_lease_lost_total counter",
            f"fre_idempotency_lease_lost_total {lost}",
        ]


class RedisIdempotencyStore(RedisIdempotencyLayout):
    """Shared ``transaction_id -> (payload fingerprint, result)`` store in Redis, over a
    blocking client. Constructor arguments: see :class:`RedisIdempotencyLayout`."""

    @classmethod
    def from_url(cls, url: str, **kwargs: Any) -> RedisIdempotencyStore:
        try:
            import redis
        except ImportError as exc:  # pragma: no cover - exercised only without the extra
            raise RuntimeError(
                "FRE_IDEMPOTENCY_BACKEND=redis requires the 'redis' extra: "
                'pip install "realtime-fraud-risk-engine[redis]"'
            ) from exc
        return cls(redis.Redis.from_url(url), **kwargs)

    def ping(self) -> None:
        """Round-trip to Redis; raises if it is unreachable (used by ``/ready``)."""
        self.client.ping()

    def claim(self, transaction_id: str, payload_fingerprint: str) -> Lookup:
        """Claim an unseen id across all replicas, or return the stored result.

        Raises :class:`~fraud_engine.idempotency.IdempotencyConflictError` if the id was
        seen with another payload and ``TimeoutError`` if a concurrent claimant is still
        scoring it after ``wait_timeout_s``.
        """
        key = self._key(transaction_id)
        deadline = time.monotonic() + self.wait_timeout_s
        while True:
            token, pending = self._pending(payload_fingerprint)
            if self.client.set(key, pending, nx=True, px=self._lease_ms):
                return self._claimed(transaction_id, token, payload_fingerprint)
            lookup = self._inspect(transaction_id, payload_fingerprint, self.client.get(key))
            if lookup is not None:
                return lookup
            # Pending elsewhere (or expired between SET and GET): wait, then retry the claim.
            if time.monotonic() >= deadline:
                raise self._timeout(transaction_id)
            time.sleep(self.poll_interval_s)

    def _compare_and_set(self, transaction_id: str, result: RiskResult | None) -> None:
        """Write ``result`` (or delete, if ``None``) only while we still own the claim."""
        from redis.exceptions import WatchError

        claim = self._pop_claim(transaction_id)
        if claim is None:
            return
        token, fp = claim
        key = self._key(transaction_id)
        for _ in range(_CAS_ATTEMPTS):
            with self.client.pipeline(transaction=True) as pipe:
                try:
                    pipe.watch(key)
                    action, value = self._plan(pipe.get(key), token, fp, result)
                    if action == "skip":
                        return
                    pipe.multi()
                    if action == "delete":
                        pipe.delete(key)
                    else:
                        pipe.set(key, value, ex=self.ttl_seconds)
                    pipe.execute()
                    return
                except WatchError:
                    continue
        # Persistent contention on a single id: leave the lease to expire rather than
        # overwrite an entry we can't prove is ours.
        self.counters.add("lease_lost")

    def complete(self, transaction_id: str, result: RiskResult) -> None:
        """Store the result of an id this process claimed (kept for ``ttl_seconds``)."""
        self._compare_and_set(transaction_id, result)

    def release(self, transaction_id: str) -> None:
        """Drop this process's pending claim after a failure so a retry can score the id."""
        self._compare_and_set(transaction_id, None)
