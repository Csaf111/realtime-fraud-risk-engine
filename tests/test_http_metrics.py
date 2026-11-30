"""HTTP response metrics: every status is counted, by route template, with bounded labels."""

from __future__ import annotations

import asyncio
import re

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from fraud_engine.api import create_app
from fraud_engine.config import Settings
from fraud_engine.http_metrics import (
    DURATION_BUCKETS_MS,
    UNMATCHED,
    HttpMetrics,
    HttpMetricsMiddleware,
    route_template,
)

from .conftest import make_txn

KEY = "score-key-0123456789abcdef"


def _count(text: str, route: str, status: int) -> int:
    m = re.search(
        rf'^fre_http_responses_total\{{route="{re.escape(route)}",status="{status}"\}} (\d+)$',
        text,
        re.M,
    )
    return int(m.group(1)) if m else 0


def _metrics(c: TestClient) -> str:
    # The /metrics response itself is counted only after it is sent, so it never sees itself.
    return c.get("/metrics").text


def test_success_counted_by_route_template(client):
    for _ in range(3):
        assert client.post("/v1/score", json=make_txn()).status_code == 200
    text = _metrics(client)
    assert _count(text, "/v1/score", 200) == 3
    assert 'fre_http_request_duration_ms_count{route="/v1/score"} 3' in text
    assert 'fre_http_request_duration_ms_bucket{route="/v1/score",le="+Inf"} 3' in text


def test_validation_errors_counted_though_handler_never_runs(client):
    bad = make_txn(isFraud=1)  # label fields are rejected with 422
    assert client.post("/v1/score", json=bad).status_code == 422
    text = _metrics(client)
    assert _count(text, "/v1/score", 422) == 1
    # fre_requests_total is counted inside the handler, so it missed the 422.
    assert 'fre_requests_total{endpoint="score"}' not in text


def test_unknown_paths_share_one_unmatched_series(client):
    for path in ("/admin", "/wp-login.php", "/v1/score/../../etc/passwd", "/x?a=1"):
        assert client.get(path).status_code == 404
    text = _metrics(client)
    assert _count(text, UNMATCHED, 404) == 4
    assert "wp-login" not in text
    assert "passwd" not in text


def test_wrong_method_labelled_with_route_template(client):
    assert client.get("/v1/score").status_code == 405
    assert _count(_metrics(client), "/v1/score", 405) == 1


def test_idempotency_conflict_counted(client):
    txn = make_txn(transaction_id="tx-1")
    assert client.post("/v1/score", json=txn).status_code == 200
    assert client.post("/v1/score", json={**txn, "amount": 5.0}).status_code == 409
    assert _count(_metrics(client), "/v1/score", 409) == 1


def test_auth_rejections_counted_before_routing():
    with TestClient(create_app(Settings(api_keys=(KEY,)))) as c:
        assert c.post("/v1/score", json=make_txn()).status_code == 401
        ok = c.post("/v1/score", json=make_txn(), headers={"authorization": f"Bearer {KEY}"})
        assert ok.status_code == 200
        text = _metrics(c)
    assert _count(text, "/v1/score", 401) == 1
    assert _count(text, "/v1/score", 200) == 1
    assert KEY not in text


def test_body_limit_rejections_counted():
    with TestClient(create_app(Settings(max_body_bytes=1024))) as c:
        big = {"transactions": [make_txn() for _ in range(20)]}
        assert c.post("/v1/score/batch", json=big).status_code == 413
        assert _count(_metrics(c), "/v1/score/batch", 413) == 1


def test_unhandled_exception_counted_as_500_and_reraised():
    class BoomError(RuntimeError):
        pass

    with TestClient(create_app(Settings()), raise_server_exceptions=False) as c:

        def explode(*_a, **_k):
            raise BoomError("boom")

        c.app.state.engine.score_detailed = explode
        assert c.post("/v1/score", json=make_txn()).status_code == 500
        assert _count(_metrics(c), "/v1/score", 500) == 1


def test_http_metrics_render_shape():
    hm = HttpMetrics()
    hm.observe("/a", 200, 0.5)
    hm.observe("/a", 200, 3.0)
    hm.observe("/a", 503, 2000.0)
    text = "\n".join(hm.render())
    assert 'fre_http_responses_total{route="/a",status="200"} 2' in text
    assert 'fre_http_responses_total{route="/a",status="503"} 1' in text
    # Cumulative buckets: 0.5 ms falls in le=1, 3 ms first in le=5, 2000 ms only in +Inf.
    assert 'fre_http_request_duration_ms_bucket{route="/a",le="1"} 1' in text
    assert 'fre_http_request_duration_ms_bucket{route="/a",le="5"} 2' in text
    assert (
        f'fre_http_request_duration_ms_bucket{{route="/a",le="{DURATION_BUCKETS_MS[-1]}"}} 2'
        in text
    )
    assert 'fre_http_request_duration_ms_bucket{route="/a",le="+Inf"} 3' in text
    assert 'fre_http_request_duration_ms_count{route="/a"} 3' in text
    assert "# TYPE fre_http_responses_total counter" in text


def test_empty_render_has_headers_only():
    lines = HttpMetrics().render()
    assert all(line.startswith("#") for line in lines)


def test_route_template_without_app_is_unmatched():
    assert route_template({"type": "http", "path": "/x"}) == UNMATCHED


def test_route_template_survives_broken_route():
    class BadRoute:
        path = "/bad"

        def matches(self, scope):
            raise ValueError("nope")

    class Router:
        routes = (BadRoute(),)

    class App:
        router = Router()

    assert route_template({"type": "http", "path": "/bad", "app": App()}) == UNMATCHED


def test_non_http_scopes_pass_through_uncounted():
    seen: list[str] = []

    async def inner(scope, receive, send):
        seen.append(scope["type"])

    hm = HttpMetrics()
    mw = HttpMetricsMiddleware(inner, hm)

    async def noop_receive():
        return {"type": "lifespan.startup"}

    async def noop_send(_m):
        return None

    asyncio.run(mw({"type": "lifespan"}, noop_receive, noop_send))
    assert seen == ["lifespan"]
    assert not hm.responses


def test_request_without_response_is_not_counted():
    async def silent(scope, receive, send):
        return None  # e.g. client disconnected before anything was sent

    hm = HttpMetrics()
    mw = HttpMetricsMiddleware(silent, hm)

    async def receive():
        return {"type": "http.disconnect"}

    async def send(_m):
        return None

    asyncio.run(mw({"type": "http", "path": "/", "method": "GET"}, receive, send))
    assert not hm.responses


def test_exception_after_response_start_keeps_real_status():
    async def late_failure(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        raise RuntimeError("stream broke")

    hm = HttpMetrics()
    mw = HttpMetricsMiddleware(late_failure, hm)

    async def receive():
        return {"type": "http.request", "body": b""}

    async def send(_m):
        return None

    with pytest.raises(RuntimeError):
        asyncio.run(mw({"type": "http", "path": "/", "method": "GET"}, receive, send))
    assert hm.responses == {(UNMATCHED, 200): 1}


def test_middleware_is_outermost():
    app = create_app(Settings())
    assert isinstance(app, FastAPI)
    # user_middleware[0] is the outermost layer in Starlette's stack.
    assert app.user_middleware[0].cls is HttpMetricsMiddleware
