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
import subprocess
import sys
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

MANIFEST_SCHEMA_VERSION = 1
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


def get_rulebook(endpoint: str, api_key: str | None) -> list[dict[str, Any]]:
    """Fetch the served pre-authorisation rulebook (``GET /v2/rules``)."""
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        endpoint.rstrip("/") + "/v2/rules", headers=headers, method="GET"
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            body = json.loads(response.read())
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"rulebook endpoint returned HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"rulebook endpoint unavailable: {exc.reason}") from exc
    if not isinstance(body, list) or not all(
        isinstance(rule, dict) and "code" in rule for rule in body
    ):
        raise RuntimeError("rulebook endpoint returned an invalid response")
    return body


def rulebook_digest(rulebook: list[dict[str, Any]]) -> str:
    """SHA-256 of the rulebook in canonical JSON (sorted keys, compact separators)."""
    canonical = json.dumps(rulebook, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    """SHA-256 of the whole input file, streamed in 1 MiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_revision(cwd: Path | None = None) -> dict[str, Any]:
    """The checked-out commit and whether tracked files differ from it.

    Returns ``None`` values (never raises) when git or a repository is unavailable, so a
    replay from an exported source tree still runs; pass ``--code-revision`` there.
    """
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return {"revision": None, "dirty": None}
    return {"revision": revision or None, "dirty": bool(status.strip())}


def build_manifest(
    *,
    input_path: Path,
    rows_scored: int,
    first_step: int | None,
    last_step: int | None,
    limit: int | None,
    endpoint: str,
    api_key_used: bool,
    rulebook: list[dict[str, Any]],
    model_versions: set[str],
    code: dict[str, Any],
) -> dict[str, Any]:
    """Machine-readable record of exactly what a replay ran on.

    Deliberately carries no wall-clock timestamp, host name or secret (the HMAC key and API
    key are never recorded), so two runs over the same inputs produce identical reports.
    """
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "dataset": {
            "file_name": input_path.name,
            "sha256": file_sha256(input_path),
            "size_bytes": input_path.stat().st_size,
            "rows_scored": rows_scored,
            "first_step": first_step,
            "last_step": last_step,
        },
        "replay": {
            "limit": limit,
            "order": "source order; non-decreasing step enforced",
            "scoring_endpoint": endpoint.rstrip("/") + "/v2/score",
            "api_key_used": api_key_used,
            "pseudonymisation": "HMAC-SHA256 truncated to 128 bits (key not recorded)",
            "random_seed": None,
            "deterministic": True,
        },
        "service": {
            "rulebook_sha256": rulebook_digest(rulebook),
            "rule_codes": sorted(str(rule["code"]) for rule in rulebook),
            "model_versions": sorted(model_versions),
        },
        "code": code,
    }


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
    code: dict[str, Any] | None = None,
) -> dict[str, Any]:
    # Pin the rulebook before the first request: a replay against an unknown policy is
    # not auditable, so an unreachable or malformed /v2/rules fails the run.
    rulebook = get_rulebook(endpoint, api_key)
    model_versions: set[str] = set()
    first_step: int | None = None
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
            if first_step is None:
                first_step = payload["step"]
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
            if result.get("model_version") is not None:
                model_versions.add(str(result["model_version"]))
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
    report["manifest"] = build_manifest(
        input_path=input_path,
        rows_scored=len(labels_and_flags),
        first_step=first_step,
        last_step=previous_step if first_step is not None else None,
        limit=limit,
        endpoint=endpoint,
        api_key_used=bool(api_key),
        rulebook=rulebook,
        model_versions=model_versions,
        code=code if code is not None else git_revision(),
    )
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
    parser.add_argument(
        "--code-revision",
        help="Record this revision in the manifest instead of asking git (e.g. in CI exports)",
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
            {"revision": args.code_revision, "dirty": None} if args.code_revision else None,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"replay failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
