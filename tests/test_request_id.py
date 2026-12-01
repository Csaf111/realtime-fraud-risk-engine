"""x-request-id on every response, via a pure ASGI middleware (no BaseHTTPMiddleware)."""

import asyncio
import uuid

import pytest
from fastapi.testclient import TestClient
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import PlainTextResponse

from fraud_engine.api import create_app
from fraud_engine.config import Settings
from fraud_engine.request_id import RequestIdMiddleware

from .conftest import make_txn

KEY = "k" * 32


def _is_uuid4(value: str) -> bool:
    return uuid.UUID(value).version == 4


def test_no_base_http_middleware_in_stack():
    app = create_app(Settings())
    classes = [m.cls for m in app.user_middleware]
    assert RequestIdMiddleware in classes
    assert BaseHTTPMiddleware not in classes


def test_echoes_caller_id_on_score(client):
    r = client.post("/v1/score", json=make_txn(), headers={"x-request-id": "req-42"})
    assert r.status_code == 200
    assert r.headers["x-request-id"] == "req-42"


@pytest.mark.parametrize("headers", [{}, {"x-request-id": ""}])
def test_generates_uuid4_when_missing_or_empty(client, headers):
    rid = client.get("/health", headers=headers).headers["x-request-id"]
    assert _is_uuid4(rid)


def test_each_request_gets_a_fresh_generated_id(client):
    ids = {client.get("/health").headers["x-request-id"] for _ in range(5)}
    assert len(ids) == 5


@pytest.mark.parametrize(
    ("method", "path", "body", "status"),
    [
        ("post", "/v1/score", {"amount": "nope"}, 422),
        ("get", "/does-not-exist", None, 404),
    ],
)
def test_error_responses_carry_the_id(client, method, path, body, status):
    kwargs = {"headers": {"x-request-id": "err-1"}}
    if body is not None:
        kwargs["json"] = body
    r = getattr(client, method)(path, **kwargs)
    assert r.status_code == status
    assert r.headers["x-request-id"] == "err-1"


def test_auth_rejection_carries_the_id():
    with TestClient(create_app(Settings(api_keys=(KEY,)))) as c:
        r = c.post("/v1/score", json=make_txn(), headers={"x-request-id": "unauth-1"})
    assert r.status_code == 401
    assert r.headers["x-request-id"] == "unauth-1"


def test_header_appears_once_and_replaces_an_inner_value():
    async def inner(scope, receive, send):
        await PlainTextResponse("x", headers={"x-request-id": "inner"})(scope, receive, send)

    # Not used as a context manager: the bare app has no lifespan handler.
    r = TestClient(RequestIdMiddleware(inner)).get("/", headers={"x-request-id": "outer"})
    assert r.headers.get_list("x-request-id") == ["outer"]


def test_non_http_scope_passes_through_untouched():
    seen = []

    async def inner(scope, receive, send):
        seen.append(scope["type"])

    asyncio.run(RequestIdMiddleware(inner)({"type": "lifespan"}, None, None))
    assert seen == ["lifespan"]
