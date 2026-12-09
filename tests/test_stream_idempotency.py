"""Idempotent redelivery in the streaming consumer (at-least-once must not double-count)."""

from __future__ import annotations

import json
from typing import Any

import pytest

from fraud_engine.idempotency import IdempotencyCache
from fraud_engine.schemas import RiskResult
from fraud_engine.scoring import RiskEngine
from fraud_engine.stream import DeadLetter, StreamProcessor, main

from .conftest import make_txn

STRIP = {"latency_ms"}


def _burst(n: int) -> list[dict[str, Any]]:
    """Transfers from different accounts to one mule: velocity drives rule R007."""
    return [
        make_txn(
            nameOrig=f"C{i}",
            nameDest="CMULE",
            type="TRANSFER",
            newbalanceDest=100.0,
            transaction_id=f"t{i}",
        )
        for i in range(n)
    ]


def _collect(
    cache: IdempotencyCache | None = None, **kwargs: Any
) -> tuple[StreamProcessor, list[RiskResult], list[DeadLetter]]:
    results: list[RiskResult] = []
    dead: list[DeadLetter] = []
    proc = StreamProcessor(RiskEngine(), results.append, dead.append, idempotency=cache, **kwargs)
    return proc, results, dead


def _dump(results: list[RiskResult]) -> list[dict[str, Any]]:
    return [r.model_dump(exclude=STRIP) for r in results]


def test_redelivery_replays_without_recording_velocity():
    txns = _burst(6)
    direct = RiskEngine()
    expected = [direct.score(t) for t in txns]

    # Every message is redelivered once straight after it was handled (crash between
    # produce and commit), and the first three again at the end (rebalance replay).
    stream = []
    for t in txns:
        stream += [json.dumps(t), json.dumps(t)]
    stream += [json.dumps(t) for t in txns[:3]]
    proc, results, dead = _collect(IdempotencyCache(100))
    stats = proc.run(stream)

    assert dead == []
    assert stats.received == 15 and stats.scored == 6 and stats.replayed == 9
    # Each redelivery re-emits the *original* result, and the first-sight results equal
    # the engine scoring each event exactly once: velocity was never re-recorded.
    first_sight = [results[2 * i] for i in range(6)]
    assert _dump(first_sight) == _dump(expected)
    for i in range(6):
        assert results[2 * i + 1] is results[2 * i]
    assert _dump(results[12:]) == _dump(expected[:3])
    assert sum(stats.decisions.values()) == 6


def test_without_store_redeliveries_inflate_velocity():
    """The failure mode being fixed: duplicates are re-scored and change later decisions."""
    txns = _burst(6)
    stream = [json.dumps(t) for t in txns for _ in range(2)]
    proc, results, _ = _collect(None)
    proc.run(stream)
    direct = RiskEngine()
    expected = [direct.score(t) for t in txns]
    assert proc.stats.scored == 12 and proc.stats.replayed == 0
    assert _dump(results[::2]) != _dump(expected)


def test_same_id_different_payload_is_dead_lettered_as_conflict():
    cache = IdempotencyCache(100)
    proc, results, dead = _collect(cache)
    proc.run(
        [
            json.dumps(make_txn(transaction_id="x")),
            json.dumps(make_txn(transaction_id="x", amount=5.0)),
        ]
    )
    assert len(results) == 1
    assert [d.reason for d in dead] == ["conflict"]
    assert "'x'" in dead[0].error and dead[0].offset == 1
    assert proc.stats.dead_letter_reasons == {"conflict": 1}
    assert cache.conflicts == 1


def test_messages_without_id_and_what_if_bypass_the_store():
    cache = IdempotencyCache(100)
    proc, _, _ = _collect(cache)
    proc.run([json.dumps(make_txn())] * 2)
    assert proc.stats.scored == 2 and len(cache) == 0

    cache = IdempotencyCache(100)
    proc, _, _ = _collect(cache, update_state=False)
    proc.run([json.dumps(make_txn(transaction_id="w"))] * 2)
    assert proc.stats.scored == 2 and proc.stats.replayed == 0 and len(cache) == 0


def test_redelivered_late_message_replays_instead_of_dead_lettering():
    proc, results, dead = _collect(IdempotencyCache(100), allowed_lateness_steps=0)
    early = json.dumps(make_txn(step=1, transaction_id="e"))
    proc.run([early, json.dumps(make_txn(step=5, transaction_id="l")), early])
    assert dead == []
    assert proc.stats.replayed == 1 and results[2] is results[0]


def test_late_rejection_releases_the_claim():
    cache = IdempotencyCache(100)
    proc, _, dead = _collect(cache, allowed_lateness_steps=0)
    proc.run([json.dumps(make_txn(step=5, transaction_id="a"))])
    proc.process(json.dumps(make_txn(step=1, transaction_id="b")))
    assert [d.reason for d in dead] == ["late"]
    # Not remembered: after a watermark reset (new partition) it is scored, not replayed.
    proc.reset_watermark()
    proc.process(json.dumps(make_txn(step=1, transaction_id="b")))
    assert proc.stats.scored == 2 and proc.stats.replayed == 0 and len(cache) == 2


def test_scoring_failure_releases_claim_and_propagates():
    cache = IdempotencyCache(100)
    proc, _, _ = _collect(cache)

    def boom(*_: Any, **__: Any) -> RiskResult:
        raise RuntimeError("engine down")

    real = proc.engine.score
    proc.engine.score = boom  # type: ignore[method-assign]
    msg = json.dumps(make_txn(transaction_id="f"))
    with pytest.raises(RuntimeError):
        proc.process(msg)
    proc.engine.score = real  # type: ignore[method-assign]
    assert proc.process(msg) is not None  # the redelivery claims and scores normally
    assert proc.stats.scored == 1 and proc.stats.replayed == 0


def test_sink_failure_redelivery_re_emits_the_stored_result():
    cache = IdempotencyCache(100)
    emitted: list[RiskResult] = []
    calls = {"n": 0}

    def flaky(r: RiskResult) -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("broker unavailable")
        emitted.append(r)

    proc = StreamProcessor(RiskEngine(), flaky, idempotency=cache)
    msg = json.dumps(make_txn(transaction_id="s"))
    with pytest.raises(OSError):
        proc.process(msg)
    assert proc.process(msg) is not None
    assert proc.stats.scored == 1 and proc.stats.replayed == 1 and len(emitted) == 1


def test_replays_are_exported_as_metric():
    proc, _, _ = _collect(IdempotencyCache(100))
    proc.run([json.dumps(make_txn(transaction_id="m"))] * 3)
    text = proc.stats.render_prometheus()
    assert "fre_stream_replayed_total 2" in text
    assert proc.stats.as_dict()["replayed"] == 2
    assert '"m"' not in text  # ids never become metric labels


def test_cli_dedups_redeliveries_with_configured_store(tmp_path, monkeypatch, capsys):
    src = tmp_path / "in.jsonl"
    a = json.dumps(make_txn(transaction_id="a"))
    src.write_text("\n".join([a, a, json.dumps(make_txn(transaction_id="a", amount=7.0))]) + "\n")
    out, dl = tmp_path / "out.jsonl", tmp_path / "dl.jsonl"
    assert main(["--input", str(src), "--output", str(out), "--dead-letter", str(dl)]) == 0
    lines = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(lines) == 2 and lines[0] == lines[1]
    assert json.loads(dl.read_text())["reason"] == "conflict"
    stats = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
    assert stats["scored"] == 1 and stats["replayed"] == 1 and stats["dead_lettered"] == 1

    # FRE_IDEMPOTENCY_CAPACITY=0 turns it off, as for the API.
    monkeypatch.setenv("FRE_IDEMPOTENCY_CAPACITY", "0")
    src.write_text("\n".join([a, a]) + "\n")
    assert main(["--input", str(src), "--output", str(out)]) == 0
    stats = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
    assert stats["scored"] == 2 and stats["replayed"] == 0
