"""Where ``POST /v1/score`` runs the engine: on the event loop, or in a worker thread.

A plain ``def`` FastAPI endpoint is dispatched to Starlette's worker-thread pool on every
request. For a per-request cost measured in tens of microseconds (the rules-only and
logistic paths, or a ``FRE_EXPLAIN_MODE=flagged`` approval), the hop itself (queueing on
the pool's capacity limiter, a thread switch there and back) is a large share of the
latency, and under the GIL the pool buys no parallelism for pure-Python CPU work anyway.

So ``/v1/score`` is an ``async`` endpoint with two execution modes:

* ``inline``: the engine runs directly on the event loop. Only safe when nothing on the
  scoring path can block on I/O, i.e. the velocity store and the idempotency store are the
  in-memory ones. One edge case remains: the in-memory idempotency store *waits* when a
  duplicate ``transaction_id`` is still being scored by another request (for instance an
  item of a ``/v1/score/batch`` call, which always runs in the pool). The inline path
  therefore claims with :meth:`~fraud_engine.idempotency.IdempotencyCache.claim_nowait`
  and, only in that case, falls back to the worker pool, where waiting is harmless.
* ``threadpool``: the previous behaviour; required for network backends (Redis), whose
  blocking clients must never run on the loop.

``FRE_SCORE_EXECUTION=auto`` (default) resolves from the *live* backends at startup:
``inline`` when both stores are in memory (or idempotency is disabled), else
``threadpool``. Asking for ``inline`` with a network backend fails fast at startup rather
than silently stalling every request on the loop.

The mode changes only *where* the same code runs. Features, rules, model, explanations,
velocity recording and idempotency semantics are identical, so scores are bit-for-bit
the same and the leakage / online-offline parity guarantees are untouched.
"""

from __future__ import annotations

from enum import StrEnum

from .idempotency import IdempotencyBackend, IdempotencyCache
from .state import VelocityStore

__all__ = ["ScoreExecution", "resolve_score_execution"]


class ScoreExecution(StrEnum):
    INLINE = "inline"
    THREADPOOL = "threadpool"


def _in_memory(store: object, idempotency: IdempotencyBackend | None) -> bool:
    return isinstance(store, VelocityStore) and (
        idempotency is None or isinstance(idempotency, IdempotencyCache)
    )


def resolve_score_execution(
    mode: str, store: object, idempotency: IdempotencyBackend | None
) -> ScoreExecution:
    """Resolve the configured mode (``auto``/``inline``/``threadpool``) against the live
    velocity and idempotency backends.

    Raises ``ValueError`` for ``inline`` with a backend that may block on I/O.
    """
    if mode == "threadpool":
        return ScoreExecution.THREADPOOL
    in_memory = _in_memory(store, idempotency)
    if mode == "inline":
        if not in_memory:
            raise ValueError(
                "FRE_SCORE_EXECUTION=inline requires in-memory velocity and idempotency "
                "backends; a network backend (e.g. Redis) would block the event loop. "
                "Use auto or threadpool."
            )
        return ScoreExecution.INLINE
    if mode == "auto":
        return ScoreExecution.INLINE if in_memory else ScoreExecution.THREADPOOL
    raise ValueError(f"unknown score execution mode {mode!r}")
