"""Chronologically replay PaySim rows against the pre-authorisation v2 API.

Dataset labels are read only after the request has been constructed and sent. Account
identifiers are HMAC-tokenised before leaving this process. The HMAC key must be stable
across replays if stable pseudonyms are required.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import hmac
import json
import math
import os
import sys
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REQUIRED = {"step", "type", "amount", "nameOrig", "oldbalanceOrg", "nameDest", "isFraud"}
ALLOWED_TYPES = {"CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"}


def tokenise(value: str, key: bytes) -> str:
    return hmac.new(key, value.encode("utf-8"), hashlib.sha256).hexdigest()[:32]


def finite_number(row: dict[str, str], field: str, line: int) -> float:
    try:
        value = float(row[field])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"line {line}: invalid {field}") from exc
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"line {line}: {field} must be finite and non-negative")
    return value


def build_request(row: dict[str, str], row_number: int, key: bytes) -> dict[str, Any]:
    step_raw = row.get("step", "")
    try:
        step = int(step_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"line {row_number}: invalid step") from exc
    if step < 0:
        raise ValueError(f"line {row_number}: step must be non-negative")
    txn_type = row.get("type", "")
    if txn_type not in ALLOWED_TYPES:
        raise ValueError(f"line {row_number}: unsupported transaction type {txn_type!r}")
    origin, destination = row.get("nameOrig", ""), row.get("nameDest", "")
    if not origin or not destination:
        raise ValueError(f"line {row_number}: account identifiers must be present")
    # PaySim oldbalanceOrg is an offline proxy, not a live ledger guarantee.
    return {
        "transaction_id": f"paysim-{row_number:012d}",
        "step": step,
        "type": txn_type,
        "amount": finite_number(row, "amount", row_number),
        "nameOrig": tokenise(origin, key),
        "available_balance": finite_number(row, "oldbalanceOrg", row_number),
        "nameDest": tokenise(destination, key),
    }


def post_score(endpoint: str, payload: dict[str, Any], api_key: str | None) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        endpoint.rstrip("/") + "/v2/score",
        data=json.dumps(payload, separators=(",", ":")).encode(),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            body = json.loads(response.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read(1024).decode("utf-8", errors="replace")
        raise RuntimeError(f"scoring API returned HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"scoring API unavailable: {exc.reason}") from exc
    if not isinstance(body, dict) or "decision" not in body:
        raise RuntimeError("scoring API returned an invalid response")
    return body


def evaluate(rows: list[tuple[int, int]]) -> dict[str, Any]:
    tp = fp = fn = tn = 0
    for label, flagged in rows:
        if label and flagged:
            tp += 1
        elif not label and flagged:
            fp += 1
        elif label and not flagged:
            fn += 1
        else:
            tn += 1
    total = len(rows)
    fraud = tp + fn
    flagged = tp + fp
    return {
        "transactions": total,
        "fraud_prevalence": fraud / total if total else 0.0,
        "flagged_count": flagged,
        "review_rate": flagged / total if total else 0.0,
        "precision": tp / flagged if flagged else None,
        "recall": tp / fraud if fraud else None,
        "confusion": {
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "true_negative": tn,
        },
        "note": (
            "REVIEW and BLOCK count as flagged; these are heuristic-policy metrics, "
            "not calibrated probabilities."
        ),
    }


def evaluate_by_type(rows: dict[str, list[tuple[int, int]]]) -> dict[str, Any]:
    """Return independent binary-policy metrics for each transaction type."""
    return {txn_type: evaluate(values) for txn_type, values in sorted(rows.items())}


def run(
    input_path: Path,
    output_path: Path,
    endpoint: str,
    api_key: str | None,
    hmac_key: bytes,
    limit: int | None,
) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    labels_and_flags: list[tuple[int, int]] = []
    labels_by_type: dict[str, list[tuple[int, int]]] = defaultdict(list)
    previous_step = -1
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with (
        input_path.open("r", newline="", encoding="utf-8") as source,
        output_path.open("w", encoding="utf-8") as target,
    ):
        reader = csv.DictReader(source)
        fields = set(reader.fieldnames or [])
        missing = REQUIRED - fields
        if missing:
            raise ValueError(f"dataset is missing required columns: {', '.join(sorted(missing))}")
        for row_number, row in enumerate(reader, start=2):
            if limit is not None and len(labels_and_flags) >= limit:
                break
            payload = build_request(row, row_number, hmac_key)
            if payload["step"] < previous_step:
                raise ValueError(
                    f"line {row_number}: PaySim rows are not ordered by non-decreasing step"
                )
            previous_step = payload["step"]
            # Critical boundary: the request contains no isFraud/isFlaggedFraud or
            # post-transaction balance columns. The label is read only after scoring.
            result = post_score(endpoint, payload, api_key)
            raw_label = row.get("isFraud", "")
            if raw_label not in {"0", "1"}:
                raise ValueError(f"line {row_number}: isFraud must be 0 or 1")
            label = int(raw_label)
            decision = str(result["decision"]).upper()
            if decision not in {"APPROVE", "REVIEW", "BLOCK"}:
                raise RuntimeError(f"unexpected decision {decision!r}")
            flagged = int(decision != "APPROVE")
            labels_and_flags.append((label, flagged))
            labels_by_type[payload["type"]].append((label, flagged))
            counts[decision] += 1
            target.write(
                json.dumps(
                    {
                        "source_row": row_number,
                        "step": payload["step"],
                        "transaction_id": payload["transaction_id"],
                        "decision": decision,
                        "risk_score": result.get("risk_score"),
                        "model_version": result.get("model_version"),
                        "is_fraud": label,
                    },
                    separators=(",", ":"),
                )
                + "\n"
            )
    report = evaluate(labels_and_flags)
    report["decisions"] = dict(sorted(counts.items()))
    report["by_transaction_type"] = evaluate_by_type(labels_by_type)
    report["source"] = input_path.name
    report["scoring_endpoint"] = endpoint.rstrip("/") + "/v2/score"
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="PaySim CSV (keep the raw dataset out of Git)")
    parser.add_argument("--endpoint", default=os.getenv("FRE_API_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/preauth-replay.jsonl"))
    parser.add_argument("--report", type=Path, default=Path("artifacts/preauth-replay-report.json"))
    parser.add_argument(
        "--limit", type=int, help="Optional deterministic row limit for smoke tests"
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    key = os.getenv("FRE_REPLAY_HMAC_KEY")
    if not key or len(key) < 32:
        parser.error("FRE_REPLAY_HMAC_KEY must be set to at least 32 characters")
    try:
        report = run(
            args.csv,
            args.output,
            args.endpoint,
            os.getenv("FRE_API_KEY"),
            key.encode(),
            args.limit,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"replay failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
