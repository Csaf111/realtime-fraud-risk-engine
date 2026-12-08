"""Graceful SIGTERM / SIGINT handling for the streaming consumer."""

from __future__ import annotations

import io
import json
import os
import signal
from collections.abc import Iterator
from typing import Any

import pytest

from fraud_engine.schemas import RiskResult
from fraud_engine.scoring import RiskEngine
from fraud_engine.stream import ShutdownSignal, StreamProcessor, consume_and_close, main

from .conftest import make_txn
from .test_stream import FakeConsumer, FakeMsg


def _msg(i: int) -> bytes:
    return json.dumps(make_txn(transaction_id=f"t{i}", step=1)).encode()


class SignallingConsumer(FakeConsumer):
    """Delivers a SIGTERM to this process while the n-th message is being polled."""

    def __init__(self, items: list[FakeMsg | None], *, signal_on_poll: int) -> None:
        super().__init__(items)
        self.polls = 0
        self.signal_on_poll = signal_on_poll
        self.closed = 0

    def poll(self, timeout: float) -> FakeMsg | None:
        self.polls += 1
        if self.polls == self.signal_on_poll:
            os.kill(os.getpid(), signal.SIGTERM)
        return super().poll(timeout)

    def close(self) -> None:
        self.closed += 1


def test_sigterm_finishes_and_commits_the_message_in_hand_then_stops():
    consumer = SignallingConsumer([FakeMsg(_msg(i), i) for i in range(5)], signal_on_poll=2)
    results: list[RiskResult] = []
    proc = StreamProcessor(RiskEngine(), results.append)
    with ShutdownSignal() as shutdown:
        stats = consume_and_close(proc, consumer, should_stop=shutdown, max_idle_polls=1)
    assert shutdown.received == signal.SIGTERM
    # The signal arrived during the 2nd poll: that message is still scored AND committed
    # (no gap between "result produced" and "offset committed"), then the loop stops.
    assert [r.transaction_id for r in results] == ["t0", "t1"]
    assert consumer.committed == [0, 1]
    assert stats.committed == 2
    assert consumer.closed == 1
    assert len(consumer.items) == 3  # left on the broker for the next owner


def test_handlers_restored_on_exit():
    before = signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)
    with ShutdownSignal() as shutdown:
        assert signal.getsignal(signal.SIGTERM) == shutdown._handle
        assert signal.getsignal(signal.SIGINT) == shutdown._handle
    assert (signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)) == before


def test_install_twice_keeps_the_original_handler():
    before = signal.getsignal(signal.SIGTERM)
    shutdown = ShutdownSignal([signal.SIGTERM])
    shutdown.install()
    shutdown.install()
    shutdown.restore()
    assert signal.getsignal(signal.SIGTERM) == before


def test_sigint_also_stops_instead_of_keyboard_interrupt():
    with ShutdownSignal() as shutdown:
        assert not shutdown()
        os.kill(os.getpid(), signal.SIGINT)
        assert shutdown()
        assert shutdown.received == signal.SIGINT


def test_second_signal_exits_immediately():
    with ShutdownSignal() as shutdown:
        os.kill(os.getpid(), signal.SIGTERM)
        with pytest.raises(SystemExit) as exc:
            os.kill(os.getpid(), signal.SIGTERM)
    assert exc.value.code == 128 + signal.SIGTERM
    assert shutdown.received == signal.SIGTERM


def test_empty_signal_list_rejected():
    with pytest.raises(ValueError):
        ShutdownSignal([])


def test_consumer_closed_even_when_the_loop_raises():
    def boom(_: RiskResult) -> None:
        raise RuntimeError("downstream unavailable")

    consumer = SignallingConsumer([FakeMsg(_msg(0), 0)], signal_on_poll=-1)
    with pytest.raises(RuntimeError, match="downstream"):
        consume_and_close(StreamProcessor(RiskEngine(), boom), consumer, max_idle_polls=1)
    assert consumer.closed == 1
    assert consumer.committed == []


def test_close_failure_is_logged_not_raised(caplog: pytest.LogCaptureFixture):
    class BadClose(FakeConsumer):
        def close(self) -> None:
            raise RuntimeError("broker gone")

    proc = StreamProcessor(RiskEngine(), lambda r: None)
    stats = consume_and_close(proc, BadClose([FakeMsg(_msg(0), 0)]), max_idle_polls=1)
    assert stats.committed == 1
    assert "close failed" in caplog.text


def test_consumer_without_close_is_fine():
    proc = StreamProcessor(RiskEngine(), lambda r: None)
    stats = consume_and_close(proc, FakeConsumer([FakeMsg(_msg(0), 0)]), max_idle_polls=1)
    assert stats.committed == 1


def test_processor_run_honours_should_stop():
    results: list[RiskResult] = []
    proc = StreamProcessor(RiskEngine(), results.append)
    proc.run([_msg(i) for i in range(4)], should_stop=lambda: len(results) >= 2)
    assert [r.transaction_id for r in results] == ["t0", "t1"]
    assert proc.stats.received == 2


class SignallingStdin(io.StringIO):
    """stdin whose lines raise SIGTERM after the first one has been read."""

    def __iter__(self) -> Iterator[str]:
        for i, line in enumerate(self.getvalue().splitlines(keepends=True)):
            if i == 1:
                os.kill(os.getpid(), signal.SIGTERM)
            yield line


def test_cli_replay_stops_cleanly_on_sigterm(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    lines = "\n".join(json.dumps(make_txn(transaction_id=f"c{i}", step=1)) for i in range(4))
    monkeypatch.setattr("sys.stdin", SignallingStdin(lines + "\n"))
    metrics = tmp_path / "stream.prom"
    before = signal.getsignal(signal.SIGTERM)
    assert main(["--input", "-", "--metrics-file", str(metrics)]) == 0
    captured = capsys.readouterr()
    ids = [json.loads(x)["transaction_id"] for x in captured.out.splitlines()]
    assert ids == ["c0"]  # stopped before touching the line read after the signal
    stats = json.loads(captured.err.strip().splitlines()[-1])
    assert stats["received"] == 1 and stats["scored"] == 1
    assert "fre_stream_received_total 1" in metrics.read_text()  # flushed at exit
    assert signal.getsignal(signal.SIGTERM) == before
