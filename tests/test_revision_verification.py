"""Deployed-revision verification (issue #102).

``/ready`` reports the Git commit the image was built from (``FRE_REVISION``), and
``scripts/wait_for_revision.py`` (called by ``scripts/smoke_test.sh`` in CD) polls it until
that exact revision is serving, with a bounded timeout. These tests cover the endpoint
contract, every poller outcome (match, stale, not ready, missing, malformed, unreachable,
timeout), the smoke-test wiring against a real HTTP server, and the CI/CD workflow wiring.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

from fraud_engine.api import create_app
from fraud_engine.config import Settings

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "wait_for_revision", ROOT / "scripts" / "wait_for_revision.py"
)
assert _spec is not None and _spec.loader is not None
wfr = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = wfr  # dataclasses resolve the module through sys.modules
_spec.loader.exec_module(wfr)

NEW = "a" * 40
OLD = "b" * 40
BASE = "https://fraud-staging.example.invalid"


# --- /ready contract -------------------------------------------------------------------


def test_ready_reports_the_configured_revision() -> None:
    with TestClient(create_app(Settings(revision=NEW.upper()))) as c:
        body = c.get("/ready").json()
    assert body["revision"] == NEW  # normalised to lowercase


def test_ready_reports_null_revision_when_unset() -> None:
    with TestClient(create_app(Settings())) as c:
        body = c.get("/ready").json()
    assert "revision" in body and body["revision"] is None


@pytest.mark.parametrize("bad", ["abc12", "g" * 40, "a" * 65, "v1.2.3", "sha256:" + "a" * 64])
def test_revision_must_be_a_hex_git_sha(bad: str) -> None:
    with pytest.raises(ValueError, match="FRE_REVISION"):
        Settings(revision=bad)


def test_revision_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FRE_REVISION", f"  {NEW[:12]}  ")
    assert Settings.from_env().revision == NEW[:12]
    monkeypatch.setenv("FRE_REVISION", "")  # Dockerfile default when GIT_SHA is not passed
    assert Settings.from_env().revision is None
    monkeypatch.setenv("FRE_REVISION", "not-a-sha")
    with pytest.raises(ValueError, match="FRE_REVISION"):
        Settings.from_env()


# --- classify ---------------------------------------------------------------------------


def _body(**doc: Any) -> bytes:
    return json.dumps(doc).encode()


@pytest.mark.parametrize(
    ("status", "body", "kind"),
    [
        (200, _body(status="ready", revision=NEW), "match"),
        (200, _body(status="ready", revision=OLD), "stale"),
        (503, _body(status="not_ready", revision=OLD), "stale"),
        (503, _body(status="not_ready", revision=NEW), "not_ready"),
        (200, _body(status="starting", revision=NEW), "not_ready"),
        (200, _body(status="ready", revision=None), "missing"),
        (200, _body(status="ready"), "missing"),  # an image older than this feature
        (200, b"<html>502 Bad Gateway</html>", "malformed"),
        (200, b"\xff\xfe", "malformed"),
        (200, b"[1, 2]", "malformed"),
        (200, _body(status="ready", revision=123), "malformed"),
        (200, _body(status="ready", revision="<script>secret.example</script>"), "malformed"),
    ],
)
def test_classify(status: int, body: bytes, kind: str) -> None:
    assert wfr.classify(status, body, NEW).kind == kind


def test_malformed_revision_value_is_never_echoed() -> None:
    obs = wfr.classify(200, _body(revision="internal-host.corp:8443"), NEW)
    assert obs.revision is None
    assert "internal-host" not in obs.describe(NEW)


# --- wait loop (fake clock, no real sleeping) -------------------------------------------


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def _scripted(*responses: Any) -> Any:
    """A fetch that returns the given responses in order, repeating the last one."""
    seen: list[str] = []

    def fetch(url: str, timeout: float) -> tuple[int, bytes]:
        seen.append(url)
        item = responses[min(len(seen) - 1, len(responses) - 1)]
        if isinstance(item, BaseException):
            raise item
        return item

    fetch.seen = seen  # type: ignore[attr-defined]
    return fetch


def _wait(fetch: Any, clock: FakeClock, timeout: float = 30.0, interval: float = 5.0) -> Any:
    lines: list[str] = []
    result = wfr.wait_for_revision(
        BASE + "/",
        NEW,
        timeout_s=timeout,
        interval_s=interval,
        fetch=fetch,
        clock=clock,
        sleep=clock.sleep,
        log=lines.append,
    )
    return (*result, lines)


def test_matching_revision_passes_on_first_poll() -> None:
    clock = FakeClock()
    fetch = _scripted((200, _body(status="ready", revision=NEW)))
    ok, obs, attempts, _ = _wait(fetch, clock)
    assert ok and obs.kind == "match" and attempts == 1
    assert clock.sleeps == []
    assert fetch.seen == [BASE + "/ready"]


def test_rollout_from_stale_to_expected_revision() -> None:
    clock = FakeClock()
    stale = (200, _body(status="ready", revision=OLD))
    fetch = _scripted(
        stale,
        stale,
        ConnectionResetError("reset by internal-host"),
        (503, _body(status="not_ready", revision=NEW)),
        (200, _body(status="ready", revision=NEW)),
    )
    ok, _, attempts, lines = _wait(fetch, clock)
    assert ok and attempts == 5
    # One line per change of observation, not per poll.
    assert [line.split(": ", 1)[1].split(",")[0] for line in lines] == [
        "HTTP 200",
        "service unreachable (connection error or timeout)",
        "HTTP 503",
        "HTTP 200",
    ]
    assert OLD in lines[0]
    assert all("internal-host" not in line for line in lines)


def test_stale_revision_times_out_and_is_never_accepted() -> None:
    clock = FakeClock()
    fetch = _scripted((200, _body(status="ready", revision=OLD)))
    ok, obs, attempts, lines = _wait(fetch, clock, timeout=12.0, interval=5.0)
    assert not ok and obs.kind == "stale" and obs.revision == OLD
    # Bounded: polls at 0, 5, 10, 12 and never sleeps past the deadline.
    assert clock.sleeps == [5.0, 5.0, 2.0]
    assert attempts == 4 and clock.now == 12.0
    assert len(lines) == 1


@pytest.mark.parametrize(
    "response",
    [(200, b"not json"), (200, _body(status="ready")), TimeoutError("timed out")],
)
def test_malformed_missing_or_unreachable_times_out(response: Any) -> None:
    ok, obs, _, _ = _wait(_scripted(response), FakeClock(), timeout=10.0)
    assert not ok and obs.kind in {"malformed", "missing", "unreachable"}


# --- CLI ---------------------------------------------------------------------------------


def test_cli_success_and_timeout(capsys: pytest.CaptureFixture[str]) -> None:
    ok = _scripted((200, _body(status="ready", revision=NEW)))
    assert wfr.main([BASE, "--expected", NEW.upper()], fetch=ok) == 0
    out = capsys.readouterr().out
    assert f"Revision {NEW} is serving and ready" in out

    stale = _scripted((200, _body(status="ready", revision=OLD)))
    code = wfr.main(
        [BASE, "--expected", NEW, "--timeout", "0.01", "--interval", "0.005"], fetch=stale
    )
    out = capsys.readouterr().out
    assert code == 1
    assert "::error title=Expected revision not observed::" in out
    assert f"running revision {OLD}, expected {NEW}" in out
    assert "example.invalid" not in out  # the base URL is never printed


@pytest.mark.parametrize(
    "argv",
    [
        [BASE, "--expected", "main"],
        [BASE, "--expected", NEW, "--timeout", "0"],
        [BASE, "--expected", NEW, "--interval", "nan"],
        ["ftp://host", "--expected", NEW],
        [BASE],
    ],
)
def test_cli_usage_errors_exit_2(argv: list[str]) -> None:
    def never(url: str, timeout: float) -> tuple[int, bytes]:
        raise AssertionError("must not poll on a usage error")

    assert wfr.main(argv, fetch=never) == 2


def test_poller_against_the_real_app() -> None:
    """End to end through the served /ready, with no network."""
    with TestClient(create_app(Settings(revision=NEW))) as c:

        def fetch(url: str, timeout: float) -> tuple[int, bytes]:
            resp = c.get(url.removeprefix(BASE))
            return resp.status_code, resp.content

        assert wfr.main([BASE, "--expected", NEW, "--timeout", "1"], fetch=fetch) == 0
        assert wfr.main([BASE, "--expected", OLD, "--timeout", "0.01"], fetch=fetch) == 1


# --- smoke_test.sh against a real HTTP server --------------------------------------------


class _Stub(BaseHTTPRequestHandler):
    revision = OLD

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send(200, {"status": "ok"})
        elif self.path == "/ready":
            self._send(200, {"status": "ready", "revision": type(self).revision})
        else:
            self._send(404, {})

    def do_POST(self) -> None:
        self.server.posted = True  # type: ignore[attr-defined]
        self._send(500, {})

    def _send(self, code: int, doc: dict[str, Any]) -> None:
        body = json.dumps(doc).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: Any) -> None:
        pass


@pytest.fixture
def stub_server() -> Iterator[ThreadingHTTPServer]:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Stub)
    srv.posted = False  # type: ignore[attr-defined]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield srv
    srv.shutdown()
    srv.server_close()


@pytest.mark.skipif(
    shutil.which("bash") is None or shutil.which("curl") is None, reason="needs bash + curl"
)
def test_smoke_test_fails_on_stale_revision_before_scoring(
    stub_server: ThreadingHTTPServer,
) -> None:
    url = f"http://127.0.0.1:{stub_server.server_address[1]}"
    env = {
        **os.environ,
        "FRE_SMOKE_EXPECTED_REVISION": NEW,
        "FRE_SMOKE_REVISION_TIMEOUT_S": "0.5",
    }
    proc = subprocess.run(
        ["bash", str(ROOT / "scripts" / "smoke_test.sh"), url],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 1
    assert "Expected revision not observed" in proc.stdout
    assert stub_server.posted is False  # never scored against the old revision


# --- workflow wiring --------------------------------------------------------------------


def _steps(workflow: str, job: str) -> dict[str, Any]:
    doc = yaml.safe_load((ROOT / ".github" / "workflows" / workflow).read_text())
    return {s.get("name", ""): s for s in doc["jobs"][job]["steps"]}


def test_cd_smoke_test_waits_for_the_deployed_commit() -> None:
    smoke = _steps("cd.yml", "deploy")["Post-deploy smoke test"]
    # Publish-only runs skip the smoke test entirely (nothing was deployed).
    assert smoke["if"] == "steps.deploy.outputs.outcome == 'deployed'"
    assert smoke["env"]["FRE_SMOKE_EXPECTED_REVISION"] == "${{ github.sha }}"
    assert "FRE_SMOKE_REVISION_TIMEOUT_S" in smoke["env"]
    # The image is built from the same commit, which the Dockerfile bakes into FRE_REVISION.
    doc = yaml.safe_load((ROOT / ".github" / "workflows" / "cd.yml").read_text())
    build_step = next(s for s in doc["jobs"]["publish"]["steps"] if s.get("id") == "build")
    assert "GIT_SHA=${{ github.sha }}" in build_step["with"]["build-args"]
    dockerfile = (ROOT / "Dockerfile").read_text()
    assert 'FRE_REVISION="${GIT_SHA}"' in dockerfile


def test_ci_docker_smoke_test_verifies_the_built_revision() -> None:
    smoke = _steps("ci.yml", "docker")["Smoke test (rules-only)"]
    assert smoke["env"]["FRE_SMOKE_EXPECTED_REVISION"] == "${{ github.sha }}"
