"""scripts/deploy.sh and the CD deploy job: a missing target can't pass as a deployment.

The script is run for real under bash with a stub ``curl`` first on PATH that records its
argv and the config it reads on stdin, so the tests check both the outcome semantics and
that the secret webhook URL never reaches argv, stdout, stderr or the step summary.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "deploy.sh"
CD = ROOT / ".github" / "workflows" / "cd.yml"

SECRET_URL = "https://deploy.example.invalid/hooks/tok_SECRET123?key=abc"
APP_URL = "https://fraud-staging.example.invalid"
IMAGE = "ghcr.io/csaf111/realtime-fraud-risk-engine@sha256:" + "a" * 64

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")

STUB_CURL = """#!/usr/bin/env bash
printf '%s\\n' "$@" > "$STUB_DIR/argv"
cat > "$STUB_DIR/stdin"
exit "${STUB_CURL_EXIT:-0}"
"""


class Run:
    def __init__(self, proc: subprocess.CompletedProcess[str], tmp: Path) -> None:
        self.code = proc.returncode
        self.stdout = proc.stdout
        self.stderr = proc.stderr
        self.outputs = _read(tmp / "gh_output")
        self.summary = _read(tmp / "gh_summary")
        self.curl_argv = _read(tmp / "argv")
        self.curl_stdin = _read(tmp / "stdin")

    @property
    def curl_called(self) -> bool:
        return (self.curl_argv or self.curl_stdin) != ""

    def everything_printed(self) -> str:
        return self.stdout + self.stderr + self.summary + self.outputs + self.curl_argv


def _read(path: Path) -> str:
    return path.read_text() if path.exists() else ""


@pytest.fixture
def run(tmp_path: Path) -> Any:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    stub = bindir / "curl"
    stub.write_text(STUB_CURL)
    stub.chmod(0o755)

    def _run(curl_exit: int = 0, **env: str) -> Run:
        full = {
            "PATH": f"{bindir}{os.pathsep}{os.environ['PATH']}",
            "STUB_DIR": str(tmp_path),
            "STUB_CURL_EXIT": str(curl_exit),
            "GITHUB_OUTPUT": str(tmp_path / "gh_output"),
            "GITHUB_STEP_SUMMARY": str(tmp_path / "gh_summary"),
            "GITHUB_SHA": "0123abc",
            "DEPLOY_ENVIRONMENT": "staging",
            "IMAGE_REF": IMAGE,
        }
        full.update(env)
        proc = subprocess.run(
            ["bash", str(SCRIPT)], env=full, capture_output=True, text=True, check=False
        )
        return Run(proc, tmp_path)

    return _run


def test_no_target_is_reported_as_publish_only_not_a_deployment(run: Any) -> None:
    r = run()
    assert r.code == 0
    assert r.outputs == "outcome=publish-only\n"
    assert "NOT deployed" in r.summary
    assert "no running service was health-checked" in r.summary
    assert "::warning title=Publish only, not deployed::" in r.stdout
    assert not r.curl_called


def test_explicit_false_behaves_like_unset(run: Any) -> None:
    r = run(DEPLOY_REQUIRED="false")
    assert r.code == 0 and r.outputs == "outcome=publish-only\n"


def test_required_environment_without_target_fails(run: Any) -> None:
    r = run(DEPLOY_REQUIRED="true", APP_URL=APP_URL)
    assert r.code == 1
    assert r.outputs == ""  # no outcome: the smoke-test gate can't read it as success
    assert "FAILED, no deploy target" in r.summary
    assert not r.curl_called


@pytest.mark.parametrize("value", ["yes", "TRUE", "1", "ture"])
def test_unrecognised_deploy_required_is_a_config_error(run: Any, value: str) -> None:
    r = run(DEPLOY_REQUIRED=value)
    assert r.code == 2
    assert "DEPLOY_REQUIRED must be 'true' or 'false'" in r.stdout
    assert r.outputs == "" and not r.curl_called


def test_missing_image_is_a_config_error(run: Any) -> None:
    r = run(IMAGE_REF="")
    assert r.code == 2 and "IMAGE_REF is empty" in r.stdout


def test_target_without_health_check_url_fails_before_deploying(run: Any) -> None:
    r = run(DEPLOY_WEBHOOK_URL=SECRET_URL)
    assert r.code == 2
    assert "cannot be marked healthy without a health-check URL" in r.stdout
    assert not r.curl_called
    assert "tok_SECRET123" not in r.everything_printed()


@pytest.mark.parametrize(
    "webhook", ["http://deploy.example.invalid/hook?tok=x", "deploy.example.invalid", "https://"]
)
def test_webhook_must_be_https(run: Any, webhook: str) -> None:
    r = run(DEPLOY_WEBHOOK_URL=webhook, APP_URL=APP_URL)
    assert r.code == 2
    assert "must be an https:// URL" in r.stdout
    assert not r.curl_called


@pytest.mark.parametrize("app_url", ["fraud.example.invalid", "ftp://x", "http://"])
def test_app_url_must_be_http_or_https(run: Any, app_url: str) -> None:
    r = run(DEPLOY_WEBHOOK_URL=SECRET_URL, APP_URL=app_url)
    assert r.code == 2 and "APP_URL must be an http:// or https:// URL" in r.stdout
    assert not r.curl_called


def test_successful_deploy_sends_payload_without_exposing_the_secret(run: Any) -> None:
    r = run(DEPLOY_WEBHOOK_URL=SECRET_URL, APP_URL=APP_URL, DEPLOY_REQUIRED="true")
    assert r.code == 0, r.stdout + r.stderr
    assert r.outputs == "outcome=deployed\n"
    assert "Healthy only if the post-deploy smoke test below passes" in r.summary
    # The URL reaches curl only through its stdin config, never argv.
    assert "--config" in r.curl_argv.splitlines() and "-" in r.curl_argv.splitlines()
    assert f'url = "{SECRET_URL}"' in r.curl_stdin
    assert 'request = "POST"' in r.curl_stdin
    assert (
        'data = "{\\"image\\":\\"' + IMAGE + '\\",\\"environment\\":\\"staging\\",'
        '\\"sha\\":\\"0123abc\\"}"'
    ) in r.curl_stdin
    assert "tok_SECRET123" not in r.everything_printed()
    assert "deploy.example.invalid" not in r.everything_printed()


def test_webhook_url_quotes_are_escaped_in_curl_config(run: Any) -> None:
    url = 'https://deploy.example.invalid/h?a="b"\\c'
    r = run(DEPLOY_WEBHOOK_URL=url, APP_URL=APP_URL)
    assert r.code == 0
    assert 'url = "https://deploy.example.invalid/h?a=\\"b\\"\\\\c"' in r.curl_stdin


def test_webhook_failure_fails_the_run_and_withholds_the_url(run: Any) -> None:
    r = run(curl_exit=22, DEPLOY_WEBHOOK_URL=SECRET_URL, APP_URL=APP_URL)
    assert r.code == 1
    assert r.outputs == ""
    assert "curl exit 22" in r.stdout
    assert "tok_SECRET123" not in r.everything_printed()
    assert "deploy.example.invalid" not in r.everything_printed()


# --- the workflow wiring -------------------------------------------------------------


def _cd() -> dict[str, Any]:
    doc: dict[str, Any] = yaml.safe_load(CD.read_text())
    return doc


def _steps(job: str) -> dict[str, dict[str, Any]]:
    return {s.get("name", s.get("uses", "")): s for s in _cd()["jobs"][job]["steps"]}


def test_deploy_job_uses_the_script_and_gates_the_smoke_test_on_a_real_deploy() -> None:
    job = _cd()["jobs"]["deploy"]
    steps = _steps("deploy")
    deploy = steps["Trigger deployment"]
    assert deploy["id"] == "deploy"
    assert deploy["run"].strip() == "./scripts/deploy.sh"
    assert deploy["env"]["DEPLOY_REQUIRED"] == "${{ vars.DEPLOY_REQUIRED }}"
    smoke = steps["Post-deploy smoke test"]
    assert smoke["if"] == "steps.deploy.outputs.outcome == 'deployed'"
    assert "continue-on-error" not in smoke and "continue-on-error" not in job
    assert job["outputs"]["outcome"] == "${{ steps.deploy.outputs.outcome }}"
    # Secrets come from the environment, never inlined.
    assert job["env"]["DEPLOY_WEBHOOK_URL"] == "${{ secrets.DEPLOY_WEBHOOK_URL }}"


def test_production_approval_gate_and_release_dependency_are_intact() -> None:
    jobs = _cd()["jobs"]
    assert "production" in jobs["deploy"]["environment"]["name"]
    assert jobs["deploy"]["needs"] == "publish"
    assert set(jobs["release"]["needs"]) == {"publish", "deploy"}
    assert jobs["release"]["if"] == "github.ref_name == 'prod'"
    release_env = _steps("release")["Create release"]["env"]
    assert release_env["DEPLOY_OUTCOME"] == "${{ needs.deploy.outputs.outcome }}"
