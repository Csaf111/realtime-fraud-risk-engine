"""SHA-256 pinning of model artifacts (FRE_MODEL_SHA256 / FRE_SHADOW_MODEL_SHA256)."""

from __future__ import annotations

import hashlib
import logging

import pytest
from fastapi.testclient import TestClient

from fraud_engine.api import create_app
from fraud_engine.artifacts import (
    ArtifactIntegrityError,
    load_model,
    load_model_verified,
    normalize_sha256,
    sha256_file,
)
from fraud_engine.config import Settings
from fraud_engine.scoring import RiskEngine
from fraud_engine.train import main as train_main


@pytest.fixture
def artifact(tmp_path, toy_model):
    path = tmp_path / "model.json"
    toy_model.save(path)
    return path


def _digest(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_sha256_file_matches_hashlib(artifact):
    assert sha256_file(artifact) == _digest(artifact)


@pytest.mark.parametrize(
    "raw",
    [
        "A" * 64,
        "  " + "a" * 64 + "\n",
        "sha256:" + "a" * 64,
        "SHA256:" + "A" * 64,
    ],
)
def test_normalize_accepts_hex_and_prefix(raw):
    assert normalize_sha256(raw) == "a" * 64


@pytest.mark.parametrize(
    "raw", ["", "abc", "g" * 64, "a" * 63, "a" * 65, "sha256:", "md5:" + "a" * 64]
)
def test_normalize_rejects_non_digests(raw):
    with pytest.raises(ValueError, match="64 hexadecimal"):
        normalize_sha256(raw)


def test_load_with_matching_pin(artifact, toy_model):
    model, digest = load_model_verified(artifact, _digest(artifact).upper())
    assert digest == _digest(artifact)
    assert model.to_dict() == toy_model.to_dict()


def test_unpinned_load_still_reports_digest(artifact):
    _, digest = load_model_verified(artifact)
    assert digest == _digest(artifact)
    assert load_model(artifact).version  # back-compat signature


def test_mismatch_refuses_before_parsing(artifact):
    good = _digest(artifact)
    artifact.write_bytes(artifact.read_bytes() + b" ")  # still valid JSON, different bytes
    with pytest.raises(ArtifactIntegrityError, match="expected " + good) as exc:
        load_model(artifact, good)
    assert isinstance(exc.value, ValueError)
    assert "{" not in str(exc.value)  # never echoes file content


def test_mismatch_on_unparseable_file_is_integrity_error(tmp_path):
    # A truncated / corrupted file fails on the digest, not with a confusing JSON error.
    path = tmp_path / "broken.json"
    path.write_bytes(b'{"model_type": "logistic_re')
    with pytest.raises(ArtifactIntegrityError):
        load_model(path, "0" * 64)


def test_settings_validate_and_normalize_pins(artifact):
    s = Settings(model_path=str(artifact), model_sha256="sha256:" + "F" * 64)
    assert s.model_sha256 == "f" * 64
    with pytest.raises(ValueError, match="model_sha256: expected a SHA-256"):
        Settings(model_path=str(artifact), model_sha256="nope")
    with pytest.raises(ValueError, match="model_sha256 requires model_path"):
        Settings(model_sha256="a" * 64)
    with pytest.raises(ValueError, match="shadow_model_sha256 requires shadow_model_path"):
        Settings(shadow_model_sha256="a" * 64)


def test_settings_from_env(monkeypatch, artifact):
    digest = _digest(artifact)
    monkeypatch.setenv("FRE_MODEL_PATH", str(artifact))
    monkeypatch.setenv("FRE_MODEL_SHA256", digest.upper())
    monkeypatch.setenv("FRE_SHADOW_MODEL_PATH", str(artifact))
    monkeypatch.setenv("FRE_SHADOW_MODEL_SHA256", "")
    s = Settings.from_env()
    assert s.model_sha256 == digest
    assert s.shadow_model_sha256 is None


def test_engine_refuses_tampered_primary(artifact):
    pin = _digest(artifact)
    artifact.write_text(artifact.read_text().replace('"version"', '"version" ', 1))
    with pytest.raises(ArtifactIntegrityError):
        RiskEngine(Settings(model_path=str(artifact), model_sha256=pin))


def test_engine_refuses_tampered_shadow(artifact, tmp_path, toy_model):
    shadow = tmp_path / "shadow.json"
    toy_model.save(shadow)
    with pytest.raises(ArtifactIntegrityError, match=r"shadow\.json"):
        RiskEngine(Settings(shadow_model_path=str(shadow), shadow_model_sha256="0" * 64))


def test_engine_records_digests_and_logs(artifact, caplog):
    digest = _digest(artifact)
    with caplog.at_level(logging.INFO, logger="fraud_engine.scoring"):
        eng = RiskEngine(
            Settings(
                model_path=str(artifact),
                model_sha256=digest,
                shadow_model_path=str(artifact),
            )
        )
    assert eng.model_sha256 == digest
    assert eng.shadow_model_sha256 == digest
    assert f"sha256 {digest}, pinned" in caplog.text
    assert f"sha256 {digest}, unpinned" in caplog.text


def test_injected_model_has_no_digest(toy_model):
    eng = RiskEngine(model=toy_model)
    assert eng.model_sha256 is None
    assert eng.shadow_model_sha256 is None


def test_ready_reports_digest_and_pin_state(artifact):
    digest = _digest(artifact)
    settings = Settings(
        model_path=str(artifact), model_sha256=digest, shadow_model_path=str(artifact)
    )
    with TestClient(create_app(settings)) as c:
        body = c.get("/ready").json()
    assert body["model_sha256"] == digest
    assert body["model_pinned"] is True
    assert body["shadow_model_sha256"] == digest

    with TestClient(create_app(Settings(model_path=str(artifact)))) as c:
        body = c.get("/ready").json()
    assert body["model_pinned"] is False
    assert "shadow_model_sha256" not in body


def test_ready_rules_only_omits_digest(client):
    body = client.get("/ready").json()
    assert "model_sha256" not in body
    assert "model_pinned" not in body


def test_train_cli_prints_pin(tmp_path, capsys):
    out = tmp_path / "m.json"
    train_main(["--synthetic", "3000", "--out", str(out), "--gap-steps", "5", "--version", "pin"])
    printed = capsys.readouterr().out
    assert f"FRE_MODEL_SHA256={sha256_file(out)}" in printed
