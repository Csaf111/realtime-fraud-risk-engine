"""Fail-fast configuration: parse errors name the variable, ranges are checked at startup."""

from __future__ import annotations

import math

import pytest

from fraud_engine.config import ConfigError, Settings
from fraud_engine.stream import main as stream_main


@pytest.mark.parametrize(
    ("name", "raw", "kind"),
    [
        ("FRE_REVIEW_THRESHOLD", "high", "a number"),
        ("FRE_HIGH_AMOUNT_THRESHOLD", "200,000", "a number"),
        ("FRE_READY_TIMEOUT_S", "2s", "a number"),
        ("FRE_MAX_BATCH_SIZE", "1.5", "an integer"),
        ("FRE_VELOCITY_WINDOW_STEPS", "24h", "an integer"),
        ("FRE_IDEMPOTENCY_TTL_SECONDS", "1e3", "an integer"),
    ],
)
def test_unparseable_value_names_the_variable(
    monkeypatch: pytest.MonkeyPatch, name: str, raw: str, kind: str
) -> None:
    monkeypatch.setenv(name, raw)
    with pytest.raises(ConfigError) as exc:
        Settings.from_env()
    assert str(exc.value) == f"{name}={raw!r} is not {kind}"


def test_config_error_is_a_value_error() -> None:
    # Existing callers that catch ValueError for bad settings keep working.
    assert issubclass(ConfigError, ValueError)


def test_long_raw_value_is_truncated_in_the_message(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FRE_MAX_BATCH_SIZE", "x" * 10_000)
    with pytest.raises(ConfigError) as exc:
        Settings.from_env()
    message = str(exc.value)
    assert message.startswith("FRE_MAX_BATCH_SIZE='xxx")
    assert message.endswith("...' is not an integer")
    assert len(message) < 120


@pytest.mark.parametrize("blank", ["", "   "])
def test_blank_numeric_values_fall_back_to_defaults(
    monkeypatch: pytest.MonkeyPatch, blank: str
) -> None:
    monkeypatch.setenv("FRE_REVIEW_THRESHOLD", blank)
    monkeypatch.setenv("FRE_MAX_BATCH_SIZE", blank)
    s = Settings.from_env()
    assert s.review_threshold == Settings().review_threshold
    assert s.max_batch_size == Settings().max_batch_size


def test_numeric_values_tolerate_surrounding_whitespace(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FRE_HIGH_AMOUNT_THRESHOLD", " 150000 ")
    monkeypatch.setenv("FRE_MAX_BATCH_SIZE", " 50 ")
    s = Settings.from_env()
    assert s.high_amount_threshold == 150_000.0
    assert s.max_batch_size == 50


@pytest.mark.parametrize("raw", ["nan", "inf", "-inf", "-1"])
def test_high_amount_threshold_rejected_at_startup(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    # Before: nan silently disabled v1 R003 and made every /v2/score request fail.
    monkeypatch.setenv("FRE_HIGH_AMOUNT_THRESHOLD", raw)
    with pytest.raises(ValueError, match="high_amount_threshold must be finite and >= 0"):
        Settings.from_env()


@pytest.mark.parametrize("value", [0.0, 1.0, 200_000.0, 1e12])
def test_high_amount_threshold_accepts_finite_non_negative(value: float) -> None:
    assert Settings(high_amount_threshold=value).high_amount_threshold == value


def test_high_amount_threshold_direct_construction_rejects_nan() -> None:
    with pytest.raises(ValueError, match="high_amount_threshold"):
        Settings(high_amount_threshold=math.nan)


def test_stream_cli_reports_bad_config_as_usage_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path,
) -> None:
    src = tmp_path / "in.jsonl"
    src.write_text("")
    monkeypatch.setenv("FRE_MAX_BATCH_SIZE", "lots")
    with pytest.raises(SystemExit) as exc:
        stream_main(["--input", str(src)])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "invalid configuration: FRE_MAX_BATCH_SIZE='lots' is not an integer" in err
    assert "Traceback" not in err


def test_stream_cli_reports_out_of_range_config_as_usage_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path,
) -> None:
    src = tmp_path / "in.jsonl"
    src.write_text("")
    monkeypatch.setenv("FRE_REVIEW_THRESHOLD", "0.9")
    monkeypatch.setenv("FRE_BLOCK_THRESHOLD", "0.5")
    with pytest.raises(SystemExit) as exc:
        stream_main(["--input", str(src)])
    assert exc.value.code == 2
    assert "invalid configuration: Require 0 <= review_threshold" in capsys.readouterr().err
