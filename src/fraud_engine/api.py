"""FastAPI application.

Run locally:  uvicorn fraud_engine.api:app --reload
"""

from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import Awaitable
from contextlib import asynccontextmanager
from typing import Any, Protocol, runtime_checkable

import anyio.to_thread
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, PlainTextResponse
from starlette.concurrency import run_in_threadpool

from . import __version__
from .auth import ApiKeyAuth, ApiKeyMiddleware
from .config import Settings
from .drift import DriftMonitor, ScoreReference
from .execution import ScoreExecution, resolve_score_execution
from .feature_drift import FeatureDriftMonitor, FeatureReference
from .feedback import FeedbackLog
from .http_metrics import HttpMetrics, HttpMetricsMiddleware
from .idempotency import (
    AsyncIdempotencyBackend,
    ClaimInFlightError,
    IdempotencyBackend,
    IdempotencyCache,
    IdempotencyConflictError,
    LookupStatus,
    build_idempotency_store,
    fingerprint,
)
from .idempotency_redis import RedisIdempotencyStore
from .idempotency_redis_async import AsyncRedisIdempotencyStore
from .limits import BodySizeLimitMiddleware
from .metrics import Metrics
from .outcomes import LabelStatus, OutcomeTracker
from .preauth_rules import PreAuthTransaction, preauth_rulebook, score_preauth
from .request_id import RequestIdMiddleware
from .schemas import (
    BatchRequest,
    BatchResponse,
    LabelBatch,
    LabelBatchResponse,
    RiskResult,
    Transaction,
)
from .scoring import RiskEngine, ScoredTransaction
from .state import AsyncVelocityBackend, VelocitySnapshot, VelocityStore, snapshot_and_record
from .state_redis import RedisVelocityStore
from .state_redis_async import AsyncRedisVelocityStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("fraud_engine.api")


def _observe(m: Metrics, scored: ScoredTransaction, served: bool = True) -> None:
    result, shadow = scored.result, scored.shadow
    if served and m.outcomes is not None:
        m.outcomes.record_decision(
            result.transaction_id,
            result.risk_score,
            result.decision.value,
            features=scored.features,
            step=scored.step,
            model_version=result.model_version,
        )
    m.observe(
        result.decision.value,
        result.latency_ms,
        risk_score=result.risk_score,
        rule_codes=[h.code for h in result.rule_hits],
    )
    if shadow is not None:
        m.observe_shadow(
            result.decision.value,
            result.risk_score,
            None if shadow.decision is None else shadow.decision.value,
            shadow.risk_score,
            shadow.latency_ms,
        )


def _score_served(
    eng: RiskEngine,
    m: Metrics,
    cache: IdempotencyBackend | None,
    txn: Transaction,
    nowait: bool = False,
) -> tuple[RiskResult, bool]:
    """Score a state-updating transaction once per ``transaction_id``.

    Returns ``(result, replayed)``. A replay returns the original result and touches neither
    velocity state nor metrics. Raises ``HTTPException`` 409 on an id reused with a different
    payload and 503 if a concurrent duplicate is still being scored.

    ``nowait`` (inline execution on the event loop, in-memory idempotency only) raises
    :class:`ClaimInFlightError` instead of waiting for a concurrent duplicate; nothing has
    been scored or recorded at that point, so the caller can retry in a worker thread.
    """
    txn_id = txn.transaction_id
    if cache is None or not txn_id:
        scored = eng.score_detailed(txn)
        _observe(m, scored)
        return scored.result, False
    fp = fingerprint(txn.model_dump())
    try:
        if nowait:
            assert isinstance(cache, IdempotencyCache)
            lookup = cache.claim_nowait(txn_id, fp)
        else:
            lookup = cache.claim(txn_id, fp)
    except IdempotencyConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except TimeoutError as exc:
        raise HTTPException(status_code=503, detail=str(exc), headers={"retry-after": "1"}) from exc
    if lookup.status is LookupStatus.REPLAY:
        assert lookup.result is not None
        return lookup.result, True
    try:
        scored = eng.score_detailed(txn)
    except BaseException:
        cache.release(txn_id)
        raise
    cache.complete(txn_id, scored.result)
    _observe(m, scored)
    return scored.result, False


async def _score_served_async(
    eng: RiskEngine,
    m: Metrics,
    cache: IdempotencyBackend | None,
    txn: Transaction,
    store: AsyncVelocityBackend,
    async_cache: AsyncIdempotencyBackend | None = None,
) -> tuple[RiskResult, bool]:
    """:func:`_score_served` for ``FRE_SCORE_EXECUTION=async``: same idempotency semantics,
    with the velocity round trip awaited on ``store`` instead of blocking a worker thread.

    With a shared (Redis) idempotency store, ``async_cache`` is its event-loop client and
    the claim, completion and any wait for a concurrent duplicate are awaited on the loop.
    Otherwise ``cache`` is in memory (or ``None``), enforced at startup; its claim never
    blocks the loop: a duplicate still in flight waits for its claim in the worker pool.
    """
    txn_id = txn.transaction_id
    if cache is None or not txn_id:
        scored = await eng.score_detailed_async(txn, store)
        _observe(m, scored)
        return scored.result, False
    if async_cache is not None:
        return await _score_served_async_shared(eng, m, async_cache, txn, txn_id, store)
    assert isinstance(cache, IdempotencyCache)
    fp = fingerprint(txn.model_dump())
    try:
        try:
            lookup = cache.claim_nowait(txn_id, fp)
        except ClaimInFlightError:
            lookup = await run_in_threadpool(cache.claim, txn_id, fp)
    except IdempotencyConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except TimeoutError as exc:
        raise HTTPException(status_code=503, detail=str(exc), headers={"retry-after": "1"}) from exc
    if lookup.status is LookupStatus.REPLAY:
        assert lookup.result is not None
        return lookup.result, True
    try:
        scored = await eng.score_detailed_async(txn, store)
    except BaseException:
        cache.release(txn_id)
        raise
    cache.complete(txn_id, scored.result)
    _observe(m, scored)
    return scored.result, False


async def _score_served_async_shared(
    eng: RiskEngine,
    m: Metrics,
    cache: AsyncIdempotencyBackend,
    txn: Transaction,
    txn_id: str,
    store: AsyncVelocityBackend,
) -> tuple[RiskResult, bool]:
    """The async path with a shared idempotency store: every round trip awaited."""
    fp = fingerprint(txn.model_dump())
    try:
        lookup = await cache.claim(txn_id, fp)
    except IdempotencyConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except TimeoutError as exc:
        raise HTTPException(status_code=503, detail=str(exc), headers={"retry-after": "1"}) from exc
    if lookup.status is LookupStatus.REPLAY:
        assert lookup.result is not None
        return lookup.result, True
    try:
        scored = await eng.score_detailed_async(txn, store)
    except BaseException:
        await cache.release(txn_id)
        raise
    await cache.complete(txn_id, scored.result)
    _observe(m, scored)
    return scored.result, False


def _preauth_cache_key(txn: PreAuthTransaction) -> tuple[str, str]:
    """The namespaced idempotency key and payload fingerprint for a v2 transaction."""
    return f"v2:{txn.transaction_id}", fingerprint(txn.model_dump(mode="json"))


def _require_preauth_idempotency(cache: IdempotencyBackend | None) -> IdempotencyBackend:
    if cache is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Idempotency is required for /v2/score; configure a non-zero idempotency capacity"
            ),
        )
    return cache


def _preauth_claim_error(exc: Exception, txn_id: str) -> HTTPException:
    """Map an idempotency claim failure to the v2 error contract (409 / 503)."""
    if isinstance(exc, IdempotencyConflictError):
        return HTTPException(
            status_code=409,
            detail=f"transaction_id {txn_id!r} was already scored with a different payload",
        )
    return HTTPException(
        status_code=503,
        detail=f"transaction_id {txn_id!r} is still being scored",
        headers={"retry-after": "1"},
    )


def _preauth_result(
    txn: PreAuthTransaction, velocity: VelocitySnapshot, settings: Settings
) -> RiskResult:
    """Evaluate the v2 rulebook on a prior-only velocity snapshot (pure CPU, no I/O)."""
    return score_preauth(
        txn,
        velocity,
        review_threshold=settings.review_threshold,
        block_threshold=settings.block_threshold,
        high_amount_threshold=settings.high_amount_threshold,
    )


def _score_preauth_served(
    eng: RiskEngine,
    cache: IdempotencyBackend | None,
    txn: PreAuthTransaction,
    settings: Settings,
    nowait: bool = False,
) -> tuple[RiskResult, bool]:
    """Score a v2 transaction once, with a namespace separate from the legacy v1 path.

    The v2 account keys and idempotency keys are namespaced so a retrospective v1 replay
    cannot contaminate pre-authorisation velocity or collide with a v2 transaction id.

    ``nowait`` (inline execution on the event loop, in-memory idempotency only) raises
    :class:`ClaimInFlightError` instead of waiting for a concurrent duplicate; nothing has
    been recorded at that point, so the caller can retry in a worker thread.
    """
    idem = _require_preauth_idempotency(cache)
    cache_key, fp = _preauth_cache_key(txn)
    try:
        if nowait:
            assert isinstance(idem, IdempotencyCache)
            lookup = idem.claim_nowait(cache_key, fp)
        else:
            lookup = idem.claim(cache_key, fp)
    except (IdempotencyConflictError, TimeoutError) as exc:
        raise _preauth_claim_error(exc, txn.transaction_id) from exc

    if lookup.status is LookupStatus.REPLAY:
        assert lookup.result is not None
        return lookup.result, True

    try:
        velocity = snapshot_and_record(
            eng.store, f"v2:{txn.nameOrig}", f"v2:{txn.nameDest}", txn.step, txn.amount
        )
        result = _preauth_result(txn, velocity, settings)
    except BaseException:
        idem.release(cache_key)
        raise
    idem.complete(cache_key, result)
    return result, False


async def _score_preauth_served_async(
    cache: IdempotencyBackend | None,
    txn: PreAuthTransaction,
    settings: Settings,
    store: AsyncVelocityBackend,
    async_cache: AsyncIdempotencyBackend | None = None,
) -> tuple[RiskResult, bool]:
    """:func:`_score_preauth_served` for ``FRE_SCORE_EXECUTION=async``.

    Same ``v2:`` namespaces, idempotency and error contract; the velocity round trip is
    awaited on ``store`` (a ``redis.asyncio`` client sharing keys with the engine's sync
    store). With a shared Redis idempotency store, ``async_cache`` is its event-loop client
    and every claim/completion is awaited; otherwise ``cache`` is in memory and a duplicate
    still in flight waits for its claim in the worker pool, never on the loop.
    """
    idem = _require_preauth_idempotency(cache)
    cache_key, fp = _preauth_cache_key(txn)
    try:
        if async_cache is not None:
            lookup = await async_cache.claim(cache_key, fp)
        else:
            assert isinstance(idem, IdempotencyCache)
            try:
                lookup = idem.claim_nowait(cache_key, fp)
            except ClaimInFlightError:
                lookup = await run_in_threadpool(idem.claim, cache_key, fp)
    except (IdempotencyConflictError, TimeoutError) as exc:
        raise _preauth_claim_error(exc, txn.transaction_id) from exc

    if lookup.status is LookupStatus.REPLAY:
        assert lookup.result is not None
        return lookup.result, True

    try:
        velocity = await store.snapshot_and_record(
            f"v2:{txn.nameOrig}", f"v2:{txn.nameDest}", txn.step, txn.amount
        )
        result = _preauth_result(txn, velocity, settings)
    except BaseException:
        if async_cache is not None:
            await async_cache.release(cache_key)
        else:
            idem.release(cache_key)
        raise
    if async_cache is not None:
        await async_cache.complete(cache_key, result)
    else:
        idem.complete(cache_key, result)
    return result, False


def _check_batch_ids(transactions: list[Transaction]) -> None:
    """Reject a batch that reuses one ``transaction_id`` for different payloads, before any
    transaction in it is scored (identical repeats are fine: they replay)."""
    seen: dict[str, str] = {}
    for t in transactions:
        if not t.transaction_id:
            continue
        fp = fingerprint(t.model_dump())
        if seen.setdefault(t.transaction_id, fp) != fp:
            raise HTTPException(
                status_code=409,
                detail=f"transaction_id {t.transaction_id!r} appears in the batch with "
                "different payloads",
            )


@runtime_checkable
class _Pingable(Protocol):
    def ping(self) -> None: ...


async def _ping(backend: _Pingable) -> None:
    """Ping one backend without blocking the event loop: a ``redis.asyncio`` client is
    awaited on the loop, a blocking client is pinged in the worker pool.

    The blocking ping is *abandoned* on cancellation (``abandon_on_cancel=True``): when
    ``FRE_READY_TIMEOUT_S`` cancels it, the probe answers at once and the worker thread
    finishes on its own (bounded by the client's socket timeout), its result ignored.
    Starlette's ``run_in_threadpool`` does not abandon, so whether a hung blocking ping
    held the probe until the thread returned depended on the installed anyio release
    (anyio 4.17.0 does hold it); this pins the bound explicitly.
    """
    if inspect.iscoroutinefunction(backend.ping):
        await backend.ping()
    else:
        await anyio.to_thread.run_sync(backend.ping, abandon_on_cancel=True)


async def _probe(name: str, ping: Awaitable[None], timeout_s: float) -> str:
    try:
        await asyncio.wait_for(ping, timeout_s)
    except Exception as exc:
        log.warning("Readiness check failed for %s: %r", name, exc)
        return f"error: {type(exc).__name__}"
    return "ok"


async def _check_dependencies(app: FastAPI, timeout_s: float) -> dict[str, str]:
    """Ping every shared backend (Redis velocity / idempotency store) the replica needs.

    With ``FRE_SCORE_EXECUTION=async`` the ``redis.asyncio`` clients that actually serve
    ``/v1/score`` and ``/v2/score`` are pinged too (``async_velocity_store``,
    ``async_idempotency_store``): they hold their own connection pools, so the blocking
    clients answering says nothing about them. Pings run concurrently and each is bounded
    by ``timeout_s``, so a hung backend yields ``error: TimeoutError`` instead of a hung
    probe.

    In-process backends have nothing to ping and are omitted. A failed ping is reported as
    ``"error: <ExceptionType>"`` only: the exception text (which can carry hostnames or
    credentials from the Redis URL) goes to the log, never to the probe response.
    """
    backends: dict[str, Any] = {
        "velocity_store": app.state.engine.store,
        "idempotency_store": app.state.idempotency,
        "async_velocity_store": getattr(app.state, "async_velocity", None),
        "async_idempotency_store": getattr(app.state, "async_idempotency", None),
    }
    pingable = {n: b for n, b in backends.items() if isinstance(b, _Pingable)}
    results = await asyncio.gather(
        *(_probe(name, _ping(b), timeout_s) for name, b in pingable.items())
    )
    return dict(zip(pingable, results, strict=True))


def _drift_monitor(settings: Settings) -> DriftMonitor | None:
    if not settings.score_reference_path:
        return None
    reference = ScoreReference.load(settings.score_reference_path)
    return DriftMonitor(reference, settings.drift_window, settings.drift_min_samples)


def _feature_drift_monitor(settings: Settings) -> FeatureDriftMonitor | None:
    if not settings.feature_reference_path:
        return None
    reference = FeatureReference.load(settings.feature_reference_path)
    return FeatureDriftMonitor(reference, settings.drift_window, settings.drift_min_samples)


def create_app(
    settings: Settings | None = None,
    engine: RiskEngine | None = None,
    async_velocity: AsyncVelocityBackend | None = None,
    async_idempotency: AsyncIdempotencyBackend | None = None,
) -> FastAPI:
    """Build the API.

    ``async_velocity`` overrides the ``redis.asyncio`` velocity client that
    ``FRE_SCORE_EXECUTION=async`` otherwise builds from ``FRE_REDIS_URL`` (tests inject a
    fake that shares state with the engine's sync store). ``async_idempotency`` does the
    same for the shared idempotency store when ``FRE_IDEMPOTENCY_BACKEND=redis``.
    """
    settings = settings or Settings.from_env()
    auth = ApiKeyAuth(settings.api_keys, settings.label_api_keys)
    http_metrics = HttpMetrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        feature_drift = _feature_drift_monitor(settings)
        app.state.engine = engine or RiskEngine(settings)
        if feature_drift is not None:
            app.state.engine.feature_observer = feature_drift.observe
        store = app.state.engine.store
        app.state.idempotency = build_idempotency_store(settings)
        app.state.score_execution = resolve_score_execution(
            settings.score_execution, store, app.state.idempotency
        )
        app.state.async_velocity = None
        owns_async_velocity = False
        if app.state.score_execution is ScoreExecution.ASYNC:
            if async_velocity is not None:
                app.state.async_velocity = async_velocity
            else:
                assert isinstance(store, RedisVelocityStore)  # enforced by resolve
                # Same URL and key layout as the engine's sync store: one shared state.
                app.state.async_velocity = AsyncRedisVelocityStore.from_url(
                    settings.redis_url, **store.layout_kwargs()
                )
                owns_async_velocity = True
        app.state.async_idempotency = None
        owns_async_idempotency = False
        idem = app.state.idempotency
        if app.state.score_execution is ScoreExecution.ASYNC and isinstance(
            idem, RedisIdempotencyStore
        ):
            if async_idempotency is not None:
                app.state.async_idempotency = async_idempotency
            else:
                # Same URL, key prefix, lease/TTL and counters as the blocking store.
                app.state.async_idempotency = AsyncRedisIdempotencyStore.from_url(
                    settings.redis_url, **idem.layout_kwargs()
                )
                owns_async_idempotency = True
        app.state.metrics = Metrics(
            drift=_drift_monitor(settings),
            feature_drift=feature_drift,
            outcomes=OutcomeTracker(
                settings.label_pending_capacity,
                settings.label_window,
                feedback=(
                    FeedbackLog(settings.feedback_log_path) if settings.feedback_log_path else None
                ),
            ),
            velocity=store if isinstance(store, VelocityStore) else None,
            idempotency=app.state.idempotency,
            auth=auth,
            http=http_metrics,
        )
        if auth.open_scopes and settings.environment in ("staging", "production"):
            log.warning(
                "API-key authentication is OFF for scope(s) %s in %s: set FRE_API_KEYS "
                "(and FRE_LABEL_API_KEYS) or enforce authentication at the gateway",
                ",".join(auth.open_scopes),
                settings.environment,
            )
        log.info(
            "Engine ready: mode=%s version=%s env=%s score_execution=%s",
            app.state.engine.mode,
            app.state.engine.model_version,
            settings.environment,
            app.state.score_execution,
        )
        try:
            yield
        finally:
            if owns_async_velocity:
                await app.state.async_velocity.aclose()
            if owns_async_idempotency:
                await app.state.async_idempotency.aclose()

    app = FastAPI(
        title="Realtime Fraud Risk Engine",
        version=__version__,
        description="Explainable real-time fraud risk scoring for PaySim-style transactions.",
        lifespan=lifespan,
    )

    # Added before the request-id middleware so it sits *inside* it: 413/400 responses
    # from the size limit still carry an x-request-id.
    app.add_middleware(BodySizeLimitMiddleware, max_body_bytes=settings.max_body_bytes)
    # Outside the size limit (an unauthenticated client gets 401 before any body handling)
    # and inside the request-id middleware (the 401 still carries an x-request-id).
    app.add_middleware(ApiKeyMiddleware, auth=auth)

    # Pure ASGI (not @app.middleware("http"), which adds BaseHTTPMiddleware's per-request
    # re-streaming overhead). Outside auth and the body limit, so their 401/413/400 carry it.
    app.add_middleware(RequestIdMiddleware)

    # Added last, so it is the outermost middleware: it sees the final status of every
    # response, including 401 (auth), 413/400 (body limit) and 422 (validation).
    app.add_middleware(HttpMetricsMiddleware, metrics=http_metrics)

    @app.get("/health", tags=["ops"])
    def health() -> dict[str, str]:
        """Liveness: the process is up."""
        return {"status": "ok", "version": __version__}

    @app.get(
        "/ready",
        tags=["ops"],
        responses={503: {"description": "A shared backend (e.g. Redis) is unreachable"}},
    )
    async def ready(request: Request) -> Any:
        """Readiness: the engine (and model, if configured) is loaded and every shared
        backend answers a ping within ``FRE_READY_TIMEOUT_S``. Returns ``503`` with
        ``status: not_ready`` otherwise, so a load balancer stops routing to a replica that
        would fail every scoring request."""
        eng: RiskEngine = request.app.state.engine
        checks = await _check_dependencies(request.app, settings.ready_timeout_s)
        healthy = all(v == "ok" for v in checks.values())
        body: dict[str, Any] = {
            "status": "ready" if healthy else "not_ready",
            "mode": eng.mode,
            "model_version": eng.model_version,
            "environment": settings.environment,
            # Git commit the image was built from (FRE_REVISION), null when not set. CD
            # polls this until it equals the commit it deployed (issue #102).
            "revision": settings.revision,
            "score_execution": str(request.app.state.score_execution),
            "drift_reference": "loaded" if request.app.state.metrics.drift else "none",
            "feature_drift_reference": (
                "loaded" if request.app.state.metrics.feature_drift else "none"
            ),
        }
        if checks:
            body["dependencies"] = checks
        if eng.model_sha256 is not None:
            body["model_sha256"] = eng.model_sha256
            body["model_pinned"] = settings.model_sha256 is not None
        if eng.shadow_model_version is not None:
            body["shadow_model_version"] = eng.shadow_model_version
        if eng.shadow_model_sha256 is not None:
            body["shadow_model_sha256"] = eng.shadow_model_sha256
        if not healthy:
            return JSONResponse(status_code=503, content=body)
        return body

    @app.post("/v1/score", response_model=RiskResult, tags=["scoring"])
    async def score(txn: Transaction, request: Request, response: Response) -> RiskResult:
        """Score one transaction and return the decision with its reasons.

        Idempotent per ``transaction_id``: a retry with the same payload returns the original
        result (header ``x-idempotent-replay: true``) without re-recording velocity; the same
        id with a different payload is rejected with ``409``.
        """
        eng: RiskEngine = request.app.state.engine
        m: Metrics = request.app.state.metrics
        m.request("score")
        cache: IdempotencyBackend | None = request.app.state.idempotency
        if request.app.state.score_execution is ScoreExecution.INLINE:
            # In-memory backends only: no I/O on this path, so skip the worker-thread hop.
            try:
                result, replayed = _score_served(eng, m, cache, txn, nowait=True)
            except ClaimInFlightError:
                # A duplicate id is mid-scoring in another request: wait for it off the loop.
                result, replayed = await run_in_threadpool(_score_served, eng, m, cache, txn)
        elif request.app.state.score_execution is ScoreExecution.ASYNC:
            # Redis velocity (and Redis idempotency, if configured) awaited on the loop
            # (redis.asyncio), no worker-thread hop.
            result, replayed = await _score_served_async(
                eng,
                m,
                cache,
                txn,
                request.app.state.async_velocity,
                request.app.state.async_idempotency,
            )
        else:
            result, replayed = await run_in_threadpool(_score_served, eng, m, cache, txn)
        if replayed:
            response.headers["x-idempotent-replay"] = "true"
        return result

    @app.post("/v2/score", response_model=RiskResult, tags=["scoring"])
    async def score_v2(txn: PreAuthTransaction, request: Request, response: Response) -> RiskResult:
        """Score with the isolated pre-authorisation rules baseline.

        This endpoint rejects post-event fields, uses a separate velocity namespace and
        replays transaction_id retries without recording velocity a second time. It runs
        where ``FRE_SCORE_EXECUTION`` says, exactly like ``/v1/score``.
        """
        m: Metrics = request.app.state.metrics
        m.request("score_v2")
        eng: RiskEngine = request.app.state.engine
        cache: IdempotencyBackend | None = request.app.state.idempotency
        mode = request.app.state.score_execution
        if mode is ScoreExecution.INLINE:
            # In-memory backends only: no I/O on this path, so skip the worker-thread hop.
            try:
                result, replayed = _score_preauth_served(eng, cache, txn, settings, nowait=True)
            except ClaimInFlightError:
                # A duplicate id is mid-scoring in another request: wait for it off the loop.
                result, replayed = await run_in_threadpool(
                    _score_preauth_served, eng, cache, txn, settings
                )
        elif mode is ScoreExecution.ASYNC:
            result, replayed = await _score_preauth_served_async(
                cache,
                txn,
                settings,
                request.app.state.async_velocity,
                request.app.state.async_idempotency,
            )
        else:
            result, replayed = await run_in_threadpool(
                _score_preauth_served, eng, cache, txn, settings
            )
        if replayed:
            response.headers["x-idempotent-replay"] = "true"
        return result

    @app.get("/v2/rules", tags=["explainability"])
    def list_preauth_rules() -> list[dict[str, object]]:
        """The pre-authorisation rulebook and stable P-prefixed reason codes."""
        return preauth_rulebook()

    @app.post("/v1/score/batch", response_model=BatchResponse, tags=["scoring"])
    def score_batch(batch: BatchRequest, request: Request) -> BatchResponse:
        """Score transactions in the order given (order matters for velocity features)."""
        if len(batch.transactions) > settings.max_batch_size:
            raise HTTPException(
                status_code=413,
                detail=f"Batch too large: max {settings.max_batch_size} transactions",
            )
        eng: RiskEngine = request.app.state.engine
        m: Metrics = request.app.state.metrics
        m.request("score_batch")
        cache: IdempotencyBackend | None = request.app.state.idempotency
        if batch.update_state and cache is not None:
            _check_batch_ids(batch.transactions)
        results = []
        for t in batch.transactions:
            if batch.update_state:
                # Same idempotency as /v1/score: a repeated id (within this batch or from an
                # earlier request) gets its original result and is not recorded again.
                result, _ = _score_served(eng, m, cache, t)
                results.append(result)
                continue
            # What-if scoring changes no state, so it bypasses the idempotency cache, and it
            # is not a served decision: don't join labels.
            scored = eng.score_detailed(t, update_state=False)
            _observe(m, scored, served=False)
            results.append(scored.result)
        return BatchResponse(results=results, count=len(results))

    @app.post("/v1/labels", response_model=LabelBatchResponse, tags=["monitoring"])
    def post_labels(batch: LabelBatch, request: Request) -> LabelBatchResponse:
        """Report delayed fraud outcomes for previously scored transactions.

        Labels feed only the ``fre_label_*`` performance metrics and, when
        ``FRE_FEEDBACK_LOG_PATH`` is set, the offline retraining log. They never change
        features, rules, the model or velocity state, so they cannot leak into later scores.
        """
        if len(batch.labels) > settings.max_batch_size:
            raise HTTPException(
                status_code=413,
                detail=f"Batch too large: max {settings.max_batch_size} labels",
            )
        m: Metrics = request.app.state.metrics
        m.request("labels")
        tracker = m.outcomes
        if tracker is None or not tracker.enabled:
            raise HTTPException(status_code=404, detail="Label tracking is disabled")
        counts = {s: 0 for s in LabelStatus}
        for label in batch.labels:
            counts[tracker.record_label(label.transaction_id, label.is_fraud)] += 1
        return LabelBatchResponse(
            matched=counts[LabelStatus.MATCHED],
            unknown=counts[LabelStatus.UNKNOWN],
            duplicate=counts[LabelStatus.DUPLICATE],
        )

    @app.get("/v1/rules", tags=["explainability"])
    def list_rules(request: Request) -> list[dict[str, object]]:
        """The full rulebook, so every reason code in a response can be looked up."""
        eng: RiskEngine = request.app.state.engine
        return [
            {"code": r.code, "description": r.description, "points": r.points} for r in eng.rules
        ]

    @app.get("/metrics", response_class=PlainTextResponse, tags=["ops"])
    def metrics(request: Request) -> str:
        return request.app.state.metrics.render()

    return app


app = create_app()
