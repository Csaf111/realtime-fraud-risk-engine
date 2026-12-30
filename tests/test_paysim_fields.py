"""One PaySim field grammar for the data-quality gate, the v2 replay and the training loader.

The property under test: the gate accepts a cell if and only if the replay does, and every
cell both accept is read as the same number by the gate, the replay and pandas (training).
"""

import csv
import io

import pytest
from scripts.replay_paysim_preauth import InProcessService, build_request, run

from fraud_engine.paysim_audit import REQUIRED, audit
from fraud_engine.paysim_fields import (
    FieldFormatError,
    parse_binary,
    parse_money,
    parse_step,
)
from fraud_engine.preprocessing import load_paysim

KEY = b"a-stable-test-key-with-at-least-32-bytes"

# Spellings the PaySim CSV uses (or a csv writer could produce) for money.
VALID_MONEY = ["0", "0.0", "9839.64", "181.00", "10000000.0", "1e+07", "1.5E3", ".5", "7.", "00012"]
# Accepted by Python's float() before this change; pandas rejects some, the gate now all.
INVALID_MONEY = [
    "",
    " 12",
    "12 ",
    "+5",
    "-1",
    "-0.0",
    "1_000",
    "\u0661\u0662",  # Arabic-Indic digits: float() reads 12, pandas refuses
    "\uff11\uff12",  # fullwidth digits
    "nan",
    "NaN",
    "inf",
    "-inf",
    "Infinity",
    "1e999",  # overflows to inf
    "0x10",
    "1,000",
    "1e",
    ".",
    "e5",
]
VALID_STEPS = ["0", "1", "743", "007"]
# int() accepts the first six; the replay used int(), so it took them while the gate refused.
INVALID_STEPS = ["+5", " 5", "5 ", "1_0", "\u0665", "\uff15", "", "-1", "1.0", "1e2", "five"]


@pytest.mark.parametrize("raw", VALID_MONEY)
def test_money_grammar_accepts_plain_decimals(raw):
    assert parse_money(raw, "amount") == float(raw)


@pytest.mark.parametrize("raw", INVALID_MONEY)
def test_money_grammar_refuses_everything_else(raw):
    with pytest.raises(FieldFormatError, match=r"^amount ") as info:
        parse_money(raw, "amount")
    assert info.value.field == "amount"
    assert raw.strip() == "" or raw not in str(info.value)  # errors never echo the cell


@pytest.mark.parametrize("raw", VALID_STEPS)
def test_step_grammar_accepts_ascii_digits(raw):
    assert parse_step(raw) == int(raw)


@pytest.mark.parametrize("raw", INVALID_STEPS)
def test_step_grammar_refuses_what_int_would_take(raw):
    with pytest.raises(FieldFormatError, match=r"^step "):
        parse_step(raw)


@pytest.mark.parametrize("raw", ["0", "1"])
def test_binary_grammar(raw):
    assert parse_binary(raw, "isFraud") == int(raw)


@pytest.mark.parametrize("raw", ["", "2", "01", " 1", "1.0", "true", "\u0661"])
def test_binary_grammar_refuses_other_spellings(raw):
    with pytest.raises(FieldFormatError, match=r"^isFraud must be 0 or 1$"):
        parse_binary(raw, "isFraud")


@pytest.mark.parametrize("raw", [None, 5, 5.0])
def test_non_string_cells_are_refused(raw):
    # A short CSV record gives None (restval); never coerce it.
    with pytest.raises(FieldFormatError):
        parse_money(raw, "amount")
    with pytest.raises(FieldFormatError):
        parse_step(raw)
    with pytest.raises(FieldFormatError):
        parse_binary(raw, "isFraud")


def _row(**overrides):
    item = dict.fromkeys(REQUIRED, "0")
    item.update(
        step="1",
        type="TRANSFER",
        amount="42.50",
        nameOrig="C1",
        nameDest="C2",
        oldbalanceOrg="100.00",
        isFraud="0",
        isFlaggedFraud="0",
    )
    item.update(overrides)
    return item


def _csv(rows) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=REQUIRED, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def _gate_accepts(tmp_path, row) -> bool:
    path = tmp_path / "gate.csv"
    path.write_text(_csv([row]), encoding="utf-8")
    try:
        audit(path)
    except ValueError:
        return False
    return True


def _replay_accepts(row) -> bool:
    try:
        build_request(row, 2, KEY)
    except ValueError:
        return False
    return True


@pytest.mark.parametrize("field", ["amount", "oldbalanceOrg"])
@pytest.mark.parametrize("raw", VALID_MONEY + INVALID_MONEY)
def test_gate_and_replay_agree_on_money_cells(tmp_path, field, raw):
    row = _row(**{field: raw})
    assert _gate_accepts(tmp_path, row) == _replay_accepts(row) == (raw in VALID_MONEY)


@pytest.mark.parametrize("raw", VALID_STEPS + INVALID_STEPS)
def test_gate_and_replay_agree_on_step_cells(tmp_path, raw):
    row = _row(step=raw)
    assert _gate_accepts(tmp_path, row) == _replay_accepts(row) == (raw in VALID_STEPS)


def test_cells_the_gate_accepts_read_identically_in_replay_and_training(tmp_path):
    # Every accepted money spelling, on nondecreasing steps that use every accepted step.
    steps = sorted(VALID_STEPS, key=int)
    steps += [steps[-1]] * (len(VALID_MONEY) - len(steps))
    rows = [
        _row(step=step, amount=amount, oldbalanceOrg=amount, newbalanceDest=amount)
        for step, amount in zip(steps, VALID_MONEY, strict=True)
    ]
    path = tmp_path / "parity.csv"
    path.write_text(_csv(rows), encoding="utf-8")
    assert audit(path)["rows"] == len(rows)  # the gate passes the whole file

    frame = load_paysim(path)  # the training loader (pandas int32 / float64)
    for index, row in enumerate(rows):
        payload = build_request(row, index + 2, KEY)
        assert payload["step"] == int(frame["step"][index]) == parse_step(row["step"])
        assert (
            payload["amount"]
            == float(frame["amount"][index])
            == parse_money(row["amount"], "amount")
        )
        assert payload["available_balance"] == float(frame["oldbalanceOrg"][index])
        assert float(frame["newbalanceDest"][index]) == parse_money(row["newbalanceDest"], "x")


@pytest.mark.parametrize("raw", ["1_000", "\u0661\u0662"])
def test_cells_float_accepts_but_pandas_refuses_now_fail_at_the_gate(tmp_path, raw):
    path = tmp_path / "drift.csv"
    path.write_text(_csv([_row(amount=raw)]), encoding="utf-8")
    with pytest.raises(ValueError):
        load_paysim(path)  # training would have failed after the gate passed
    with pytest.raises(ValueError, match="line 2: invalid amount: must be an unsigned decimal"):
        audit(path)


@pytest.mark.parametrize("raw", [" 1", "1.0", "true"])
def test_replay_refuses_a_label_the_gate_refuses(tmp_path, raw):
    path = tmp_path / "label.csv"
    path.write_text(_csv([_row(isFraud=raw)]), encoding="utf-8")
    assert not _gate_accepts(tmp_path, _row(isFraud=raw))
    with (
        InProcessService() as service,
        pytest.raises(ValueError, match="line 2: invalid isFraud: must be 0 or 1"),
    ):
        run(path, tmp_path / "events.jsonl", "", None, KEY, None, None, service=service)
