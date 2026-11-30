"""HTTP response metrics by route template and status code.

``fre_requests_total`` is counted inside the handlers, so it only sees requests that were
authenticated, fit the body limit and passed validation. The responses an operator most
wants to alert on (``401``, ``409``, ``413``, ``422``, ``5xx``) never reach it.
:class:`HttpMetricsMiddleware` is a pure ASGI middleware placed outside every other
middleware, so it observes the final status of *every* HTTP response:

* ``fre_http_responses_total{route, status}``: responses by route template and status code;
* ``fre_http_request_duration_ms{route}``: wall-clock time from the request reaching the
  middleware until the response finished sending.

Cardinality is bounded by construction. ``route`` is the *template* of the matched route
(``/v1/score``), never the raw path, and any path that matches no route is labelled
``unmatched``, so scanners probing random URLs add one series, not one per URL. ``status``
is the numeric code. Nothing from the request (headers, body, query) is ever exported.

An exception that escapes the app is counted as ``500`` and re-raised, so Starlette's
server-error handler still renders it. A request that ends without any response (the client
disconnected first) is not counted.
"""

from __future__ import annotations

import threading
import time
from collections import Counter
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

from starlette.routing import Match

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

__all__ = ["DURATION_BUCKETS_MS", "UNMATCHED", "HttpMetrics", "HttpMetricsMiddleware"]

UNMATCHED = "unmatched"
DURATION_BUCKETS_MS = (1, 2, 5, 10, 25, 50, 100, 250, 500, 1000)


class HttpMetrics:
    """Thread-safe counters for HTTP responses, rendered in Prometheus text format."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.responses: Counter[tuple[str, int]] = Counter()
        self.duration_buckets: Counter[tuple[str, float]] = Counter()
        self.duration_sum: dict[str, float] = {}
        self.duration_count: Counter[str] = Counter()

    def observe(self, route: str, status: int, duration_ms: float) -> None:
        with self._lock:
            self.responses[(route, status)] += 1
            self.duration_sum[route] = self.duration_sum.get(route, 0.0) + duration_ms
            self.duration_count[route] += 1
            for b in DURATION_BUCKETS_MS:
                if duration_ms <= b:
                    self.duration_buckets[(route, b)] += 1

    def render(self) -> list[str]:
        with self._lock:
            lines = [
                "# HELP fre_http_responses_total HTTP responses by route template and status.",
                "# TYPE fre_http_responses_total counter",
            ]
            lines += [
                f'fre_http_responses_total{{route="{r}",status="{s}"}} {v}'
                for (r, s), v in sorted(self.responses.items())
            ]
            lines += [
                "# HELP fre_http_request_duration_ms HTTP request duration in milliseconds.",
                "# TYPE fre_http_request_duration_ms histogram",
            ]
            for r in sorted(self.duration_count):
                lines += [
                    f'fre_http_request_duration_ms_bucket{{route="{r}",le="{b}"}} '
                    f"{self.duration_buckets[(r, b)]}"
                    for b in DURATION_BUCKETS_MS
                ]
                lines += [
                    f'fre_http_request_duration_ms_bucket{{route="{r}",le="+Inf"}} '
                    f"{self.duration_count[r]}",
                    f'fre_http_request_duration_ms_sum{{route="{r}"}} {self.duration_sum[r]:.3f}',
                    f'fre_http_request_duration_ms_count{{route="{r}"}} {self.duration_count[r]}',
                ]
        return lines


def route_template(scope: Scope) -> str:
    """The template of the route serving ``scope``, or :data:`UNMATCHED`.

    The router stores the matched route in ``scope["route"]``. Responses produced before
    routing (a ``401`` from authentication, a ``413`` from the body limit) don't have it, so
    the app's routes are matched here instead: a full match wins, then a partial one (same
    path, other method, which the router answers with ``405``).
    """
    path = getattr(scope.get("route"), "path", None)
    if isinstance(path, str):
        return path
    app = scope.get("app")
    routes = getattr(getattr(app, "router", None), "routes", ())
    partial: str | None = None
    for route in routes:
        try:
            match, _ = route.matches(scope)
        except Exception:  # a malformed scope must never break the response
            continue
        candidate = getattr(route, "path", None)
        if not isinstance(candidate, str):
            continue
        if match == Match.FULL:
            return candidate
        if match == Match.PARTIAL and partial is None:
            partial = candidate
    return partial if partial is not None else UNMATCHED


class HttpMetricsMiddleware:
    """Count every HTTP response by route template and status code."""

    def __init__(self, app: ASGIApp, metrics: HttpMetrics) -> None:
        self.app = app
        self.metrics = metrics

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        start = time.perf_counter()
        status: int | None = None

        async def tracking_send(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = int(message["status"])
            await send(message)

        try:
            await self.app(scope, receive, tracking_send)
        except Exception:
            self._record(scope, status if status is not None else 500, start)
            raise
        if status is not None:
            self._record(scope, status, start)

    def _record(self, scope: Scope, status: int, start: float) -> None:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        self.metrics.observe(route_template(scope), status, elapsed_ms)
