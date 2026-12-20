"""Streaming PaySim dataset integrity audit; never uses labels as model features.

Provenance pinning: the audit hashes the exact bytes it parses (one pass, no re-open), so
the report's ``dataset.sha256`` / ``dataset.size_bytes`` identify the file the counts came
from. Pass ``expected_sha256`` / ``expected_size`` (CLI: ``--expect-sha256`` /
``--expect-size``) to fail closed when the local copy is not the pinned one: a different
Kaggle revision, a truncated download or a hand-edited file. Same digest convention as the
replay run manifest (``manifest.dataset.sha256``), so the two can be checked against each
other.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from .artifacts import normalize_sha256

REQUIRED = (
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud",
)
MONEY = ("amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest")
TYPES = frozenset({"CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"})
_CHUNK = 1 << 20


class DatasetProvenanceError(ValueError):
    """The dataset's size or SHA-256 does not match the pinned value."""


class _HashingReader(io.RawIOBase):
    """Raw byte stream that feeds every byte it returns into a SHA-256 digest."""

    def __init__(self, raw: io.BufferedIOBase) -> None:
        self._raw = raw
        self.digest = hashlib.sha256()
        self.size = 0

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        view = memoryview(buffer).cast("B")
        data = self._raw.read(len(view))
        n = len(data)
        view[:n] = data
        self.digest.update(data)
        self.size += n
        return n

    def drain(self) -> None:
        """Hash whatever the parser has not consumed, so the digest covers the whole file."""
        for chunk in iter(lambda: self._raw.read(_CHUNK), b""):
            self.digest.update(chunk)
            self.size += len(chunk)


def audit(
    path: str | Path,
    *,
    expected_sha256: str | None = None,
    expected_size: int | None = None,
) -> dict[str, Any]:
    """Validate the complete CSV and return an aggregate, identifier-free report.

    Raises ValueError on the first invalid row; no partial success report is returned.
    With ``expected_size`` the file size is checked before any row is read; with
    ``expected_sha256`` the digest of the bytes parsed is checked after the pass. Either
    mismatch raises :class:`DatasetProvenanceError`, which takes precedence over a row
    error: a wrong file is reported as the wrong file, not as its first odd row.
    """
    path = Path(path)
    expected = normalize_sha256(expected_sha256) if expected_sha256 is not None else None
    if expected_size is not None:
        if expected_size < 0:
            raise ValueError("expected size must be a nonnegative number of bytes")
        actual_size = path.stat().st_size
        if actual_size != expected_size:
            raise DatasetProvenanceError(
                f"dataset {path.name!r} is {actual_size} bytes, expected {expected_size}"
            )
    with path.open("rb") as raw:
        hasher = _HashingReader(raw)
        buffered = io.BufferedReader(hasher, buffer_size=_CHUNK)
        text = io.TextIOWrapper(buffered, encoding="utf-8-sig", newline="")
        try:
            report = _scan(text)
        except (ValueError, UnicodeError, csv.Error) as exc:
            if expected is not None:
                hasher.drain()
                _check_digest(path, hasher.digest.hexdigest(), expected, cause=exc)
            raise
        hasher.drain()
    sha256 = hasher.digest.hexdigest()
    if expected is not None:
        _check_digest(path, sha256, expected)
    report["dataset"] = {
        "file_name": path.name,
        "sha256": sha256,
        "size_bytes": hasher.size,
        "pinned": expected is not None,
    }
    return report


def _check_digest(
    path: Path, actual: str, expected: str, cause: BaseException | None = None
) -> None:
    if actual != expected:
        raise DatasetProvenanceError(
            f"dataset {path.name!r} has sha256 {actual}, expected {expected}"
        ) from cause


def _scan(handle: io.TextIOWrapper) -> dict[str, Any]:
    count = fraud = flagged = 0
    previous_step = -1
    by_type: Counter[str] = Counter()
    fraud_by_type: Counter[str] = Counter()
    flagged_by_type: Counter[str] = Counter()
    flagged_true_fraud = 0
    distinct_steps = 0
    first_step: int | None = None
    reader = csv.DictReader(handle, restkey="__extra__", restval=None)
    headers = reader.fieldnames
    if headers is None or len(headers) != len(set(headers)):
        raise ValueError("missing or duplicate CSV headers")
    if set(headers) != set(REQUIRED):
        raise ValueError("PaySim columns differ from expected schema")
    for line, row in enumerate(reader, start=2):
        if "__extra__" in row or any(value is None for value in row.values()):
            raise ValueError(f"line {line}: malformed CSV record")
        raw_step = row["step"]
        if not raw_step.isascii() or not raw_step.isdecimal():
            raise ValueError(f"line {line}: step must be a nonnegative integer")
        step = int(raw_step)
        if step < previous_step:
            raise ValueError(f"line {line}: nonchronological step")
        if step != previous_step:
            distinct_steps += 1
            if first_step is None:
                first_step = step
        previous_step = step
        if row["type"] not in TYPES:
            raise ValueError(f"line {line}: unknown transaction type")
        if not row["nameOrig"] or not row["nameDest"]:
            raise ValueError(f"line {line}: empty account identifier")
        for field in MONEY:
            try:
                value = float(row[field])
            except ValueError as exc:
                raise ValueError(f"line {line}: invalid {field}") from exc
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"line {line}: invalid {field}")
        for field in ("isFraud", "isFlaggedFraud"):
            if row[field] not in ("0", "1"):
                raise ValueError(f"line {line}: invalid {field}")
        count += 1
        fraud += int(row["isFraud"])
        flagged += int(row["isFlaggedFraud"])
        by_type[row["type"]] += 1
        if row["isFraud"] == "1":
            fraud_by_type[row["type"]] += 1
        if row["isFlaggedFraud"] == "1":
            flagged_by_type[row["type"]] += 1
            flagged_true_fraud += int(row["isFraud"])
    if count == 0:
        raise ValueError("empty dataset")
    return {
        "rows": count,
        "fraud_rows": fraud,
        "fraud_prevalence": fraud / count,
        "flagged_rows": flagged,
        "min_step": first_step,
        "max_step": previous_step,
        "distinct_steps": distinct_steps,
        "transactions_by_type": dict(sorted(by_type.items())),
        "fraud_by_type": {kind: fraud_by_type[kind] for kind in sorted(TYPES)},
        "flagged_by_type": {kind: flagged_by_type[kind] for kind in sorted(TYPES)},
        "flagged_true_fraud": flagged_true_fraud,
        "flagged_false_positive": flagged - flagged_true_fraud,
        "unflagged_fraud": fraud - flagged_true_fraud,
        "schema": "PaySim-v1",
        "status": "passed",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate PaySim CSV before modelling")
    parser.add_argument("csv_path", type=Path)
    parser.add_argument(
        "--expect-sha256",
        metavar="HEX",
        help="fail (exit 2) unless the file's SHA-256 equals this pinned digest",
    )
    parser.add_argument(
        "--expect-size",
        metavar="BYTES",
        type=int,
        help="fail (exit 2) before reading any row unless the file is exactly this size",
    )
    args = parser.parse_args()
    if args.expect_sha256 is not None:
        try:
            normalize_sha256(args.expect_sha256)
        except ValueError as exc:
            parser.error(f"--expect-sha256: {exc}")
    if args.expect_size is not None and args.expect_size < 0:
        parser.error("--expect-size must be a nonnegative number of bytes")
    try:
        report = audit(
            args.csv_path,
            expected_sha256=args.expect_sha256,
            expected_size=args.expect_size,
        )
    except (ValueError, OSError, UnicodeError, csv.Error) as exc:
        parser.exit(2, f"PaySim audit failed: {exc}\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
