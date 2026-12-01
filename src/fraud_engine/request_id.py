"""Request correlation id on every HTTP response, as a pure ASGI middleware.

The API echoes the caller's ``x-request-id`` on every response, including ``401``, ``413``
and ``422`` produced by inner middleware or validation. The header is untrusted input, so
only a short, printable token passes :func:`~fraud_engine.request_ids.safe_request_id`;
anything missing, empty, oversized or malformed is replaced by a generated UUID4 (see
``docs/request-correlation.md``).

This used to be a ``@app.middleware("http")`` function. That decorator wraps the app in
Starlette's ``BaseHTTPMiddleware``, which re-streams every response through an extra task
and memory channel; on ``/v1/score`` that wrapper cost about a quarter of the end-to-end
request time. A pure ASGI middleware only rewrites the ``http.response.start`` message, so
the per-request cost is one header lookup and one header write.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

from starlette.datastructures import MutableHeaders

from .request_ids import safe_request_id

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

HEADER = "x-request-id"
_HEADER_BYTES = HEADER.encode("latin-1")

__all__ = ["HEADER", "RequestIdMiddleware"]


def _incoming_id(scope: Scope) -> str | None:
    """The first non-empty ``x-request-id`` request header, if any (header names in the
    ASGI scope are already lower-cased)."""
    for name, value in scope.get("headers") or ():
        if name == _HEADER_BYTES and value:
            return bytes(value).decode("latin-1")
    return None


class RequestIdMiddleware:
    """Set ``x-request-id`` on every HTTP response: the caller's id if it is a safe token,
    otherwise a new UUID4."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        rid = safe_request_id(_incoming_id(scope))

        async def send_with_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers[HEADER] = rid  # replaces any value an inner layer set
            await send(message)

        await self.app(scope, receive, send_with_id)
