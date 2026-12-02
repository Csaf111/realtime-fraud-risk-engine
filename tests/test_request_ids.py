"""Boundary tests for client-provided correlation IDs."""

import re

import pytest

from fraud_engine.request_ids import safe_request_id


def test_valid_correlation_ids_preserved():
    for candidate in ("abc-123", "trace_1.2:3", "A" * 128):
        assert safe_request_id(candidate) == candidate


def test_invalid_correlation_ids_replaced_with_uuid():
    for candidate in (None, "", "a" * 129, " leading", "a/b", "a\nb", "é", "a,b"):
        result = safe_request_id(candidate)
        assert result != candidate
        assert re.fullmatch(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}", result)


UUID4 = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[0-9a-f]{4}-[0-9a-f]{12}")


@pytest.mark.parametrize(
    "invalid",
    # Sent as raw bytes, as a misbehaving client would: httpx refuses to encode a non-ASCII
    # *str* header value, which would crash the test before any request is made.
    [b"a" * 129, b"a,b", "é".encode("latin-1"), "é".encode(), b"a b", b"-leading"],
)
def test_api_does_not_reflect_untrusted_request_id(client, invalid):
    response = client.get("/health", headers={"x-request-id": invalid})
    assert response.status_code == 200
    assert UUID4.fullmatch(response.headers["x-request-id"])


def test_error_responses_carry_a_sanitised_id(client):
    response = client.post("/v1/score", json={"amount": "nope"}, headers={"x-request-id": b"a,b"})
    assert response.status_code == 422
    assert UUID4.fullmatch(response.headers["x-request-id"])


def test_api_preserves_valid_request_id(client):
    response = client.get("/health", headers={"x-request-id": "trace-2026:11"})
    assert response.headers["x-request-id"] == "trace-2026:11"
