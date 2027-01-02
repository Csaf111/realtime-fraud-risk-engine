#!/usr/bin/env python3
"""Wait until a deployed service reports the expected revision on ``/ready``.

A deploy webhook usually returns before the new image is serving: for a while the URL still
reaches the previous revision, which passes every smoke check. This script closes that gap
(issue #102). It polls ``GET <base>/ready`` until the response is ``200`` with
``status: ready`` and ``revision`` equal to the expected Git commit SHA, and fails if that is
not observed within a bounded timeout. The old revision is never accepted as healthy for the
new release.

Usage:
    python3 scripts/wait_for_revision.py BASE_URL --expected <git-sha> [--timeout 300]
        [--interval 5] [--request-timeout 5]

Exit status: 0 = expected revision observed and ready; 1 = timed out (the last observation
is printed); 2 = usage error (e.g. the expected revision is not a hex Git SHA).

Diagnostics are non-sensitive by construction: the base URL, response bodies and error text
(which can name hosts) are never printed. Only the HTTP status, ``/ready`` status and a
revision value that is itself a hex SHA are reported; anything else is ``malformed``.

Standard library only, so the CD runner needs nothing installed.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass

# Same contract as FRE_REVISION in fraud_engine.config: a lowercase hex Git object name
# (abbreviated or full SHA-1, or SHA-256).
_SHA = re.compile(r"[0-9a-f]{7,64}")

# fetch(url, timeout) -> (http_status, body_bytes); raises OSError on transport failure.
Fetch = Callable[[str, float], tuple[int, bytes]]


@dataclass(frozen=True)
class Observation:
    """One poll of ``/ready``, reduced to fields that are safe to print."""

    kind: str  # match | stale | not_ready | missing | malformed | unreachable
    http_status: int | None = None
    revision: str | None = None

    def describe(self, expected: str) -> str:
        status = f"HTTP {self.http_status}" if self.http_status is not None else "no response"
        if self.kind == "match":
            return f"{status}, ready, revision {self.revision} (expected)"
        if self.kind == "stale":
            return f"{status}, running revision {self.revision}, expected {expected}"
        if self.kind == "not_ready":
            return f"{status}, revision {self.revision} reported but not ready yet"
        if self.kind == "missing":
            return f"{status}, /ready reports no revision (FRE_REVISION unset or an older image)"
        if self.kind == "unreachable":
            return "service unreachable (connection error or timeout)"
        return f"{status}, malformed /ready response"


def classify(http_status: int, body: bytes, expected: str) -> Observation:
    """Turn one ``/ready`` response into an :class:`Observation`."""
    try:
        doc = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return Observation("malformed", http_status)
    if not isinstance(doc, dict):
        return Observation("malformed", http_status)
    if "revision" not in doc or doc["revision"] is None:
        return Observation("missing", http_status)
    revision = doc["revision"]
    if not isinstance(revision, str) or not _SHA.fullmatch(revision):
        return Observation("malformed", http_status)
    if revision != expected:
        return Observation("stale", http_status, revision)
    if http_status == 200 and doc.get("status") == "ready":
        return Observation("match", http_status, revision)
    return Observation("not_ready", http_status, revision)


def _urllib_fetch(url: str, timeout: float) -> tuple[int, bytes]:
    req = urllib.request.Request(url, headers={"accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read(65536)
    except urllib.error.HTTPError as exc:  # 503 not_ready still carries a JSON body
        try:
            return exc.code, exc.read(65536)
        finally:
            exc.close()


def wait_for_revision(
    base_url: str,
    expected: str,
    *,
    timeout_s: float,
    interval_s: float,
    request_timeout_s: float = 5.0,
    fetch: Fetch = _urllib_fetch,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] = print,
) -> tuple[bool, Observation, int]:
    """Poll until the expected revision is ready or ``timeout_s`` elapses.

    Returns ``(ok, last_observation, attempts)``. Polls at least once, and never sleeps
    past the deadline. A line is logged only when the observation changes, so a long
    rollout does not flood the job log.
    """
    url = base_url.rstrip("/") + "/ready"
    deadline = clock() + timeout_s
    attempts = 0
    last: Observation | None = None
    while True:
        attempts += 1
        try:
            obs = classify(*fetch(url, request_timeout_s), expected)
        except (OSError, ValueError):  # URLError, timeouts, connection resets, bad status line
            obs = Observation("unreachable")
        if obs != last:
            log(f"attempt {attempts}: {obs.describe(expected)}")
        last = obs
        if obs.kind == "match":
            return True, obs, attempts
        remaining = deadline - clock()
        if remaining <= 0:
            return False, obs, attempts
        sleep(min(interval_s, remaining))


def _positive(text: str) -> float:
    value = float(text)
    if not (value > 0 and value < float("inf")):
        raise argparse.ArgumentTypeError(f"must be a finite number > 0 (got {text!r})")
    return value


def main(argv: list[str] | None = None, *, fetch: Fetch = _urllib_fetch) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("base_url", help="service base URL (not printed)")
    parser.add_argument("--expected", required=True, help="expected Git commit SHA")
    parser.add_argument("--timeout", type=_positive, default=300.0, help="seconds (300)")
    parser.add_argument("--interval", type=_positive, default=5.0, help="seconds between polls")
    parser.add_argument("--request-timeout", type=_positive, default=5.0, help="per poll")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return 2 if exc.code else 0
    expected = args.expected.strip().lower()
    if not _SHA.fullmatch(expected):
        print("error: --expected must be a 7-64 character hex Git commit SHA", file=sys.stderr)
        return 2
    if not args.base_url.startswith(("http://", "https://")):
        print("error: BASE_URL must be an http:// or https:// URL", file=sys.stderr)
        return 2
    print(f"Waiting up to {args.timeout:g}s for /ready to report revision {expected}")
    ok, last, attempts = wait_for_revision(
        args.base_url,
        expected,
        timeout_s=args.timeout,
        interval_s=args.interval,
        request_timeout_s=args.request_timeout,
        fetch=fetch,
    )
    if ok:
        print(f"Revision {expected} is serving and ready (after {attempts} poll(s))")
        return 0
    print(
        f"::error title=Expected revision not observed::Timed out after {args.timeout:g}s and "
        f"{attempts} poll(s) waiting for revision {expected}; last observation: "
        f"{last.describe(expected)}. The new release is not marked healthy."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
