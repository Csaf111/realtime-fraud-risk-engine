"""One field grammar for every reader of the raw PaySim CSV.

The data-quality gate (:mod:`fraud_engine.paysim_audit`), the v2 pre-authorisation replay
(``scripts/replay_paysim_preauth.py``) and the training loader
(:func:`fraud_engine.preprocessing.load_paysim`, pandas) used to parse the same cells three
ways. Python's ``int`` / ``float`` accept spellings the CSV never contains and pandas
rejects: ``"1_000"``, ``" 12"``, ``"+5"`` and non-ASCII digits such as ``"١٢"``. So a file
could pass the gate and then fail, or be read differently, in training, and the replay
accepted steps (``"+5"``, ``" 5"``) that the gate refused.

This module is the single definition both the gate and the replay now use:

* ``step``: one or more ASCII digits (``0-9``), nothing else.
* money fields: an unsigned ASCII decimal literal with an optional exponent
  (``"9839.64"``, ``"0"``, ``".5"``, ``"1e+07"``) whose value is finite; no sign,
  whitespace, underscores, ``nan`` / ``inf`` spellings or non-ASCII digits.
* labels and flags: exactly ``"0"`` or ``"1"``.

Every value this grammar accepts is parsed to the same number by ``int`` / ``float`` here
and by pandas' ``int32`` / ``float64`` reader in training (a test checks this), so the gate
passing means the downstream readers agree on the data. Errors name the field, never the
value: an identifier-free report stays identifier-free when it fails.
"""

from __future__ import annotations

import math
import re

#: Unsigned decimal integer, ASCII digits only.
STEP_PATTERN = re.compile(r"[0-9]+", re.ASCII)
#: Unsigned decimal literal with optional fraction and exponent, ASCII only.
MONEY_PATTERN = re.compile(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", re.ASCII)
#: The only spellings of a binary label or flag.
BINARY_VALUES = frozenset({"0", "1"})


class FieldFormatError(ValueError):
    """A raw PaySim cell is not in the shared field grammar."""

    def __init__(self, field: str, reason: str) -> None:
        super().__init__(f"{field} {reason}")
        self.field = field
        self.reason = reason


def parse_step(raw: object, field: str = "step") -> int:
    """Return a ``step`` cell as a nonnegative int, or raise :class:`FieldFormatError`."""
    if not isinstance(raw, str) or STEP_PATTERN.fullmatch(raw) is None:
        raise FieldFormatError(field, "must be a nonnegative integer (ASCII digits only)")
    return int(raw)


def parse_money(raw: object, field: str) -> float:
    """Return a money cell as a finite nonnegative float, or raise :class:`FieldFormatError`."""
    if not isinstance(raw, str) or MONEY_PATTERN.fullmatch(raw) is None:
        raise FieldFormatError(field, "must be an unsigned decimal number")
    value = float(raw)
    if not math.isfinite(value):
        raise FieldFormatError(field, "must be finite")
    return value


def parse_binary(raw: object, field: str) -> int:
    """Return a label / flag cell as ``0`` or ``1``, or raise :class:`FieldFormatError`."""
    if not isinstance(raw, str) or raw not in BINARY_VALUES:
        raise FieldFormatError(field, "must be 0 or 1")
    return int(raw)
