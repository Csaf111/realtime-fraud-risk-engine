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
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Protocol

from fraud_engine.baseline import (
    DEFAULT_AMOUNT_THRESHOLD,
    AmountBaseline,
    compare_with_baseline,
    ranking_quality,
)
from fraud_engine.evaluation import (
    DEFAULT_SLICE_STEPS,
    decision_tier_report,
    operating_point_report,
    outcome_report,
    rule_attribution_report,
    time_slice_report,
    value_report,
)
from fraud_engine.paysim_fields import FieldFormatError, parse_binary, parse_money, parse_step

MANIFEST_SCHEMA_VERSION = 1
REQUIRED = {"step", "type", "amount", "nameOrig", "oldbalanceOrg", "nameDest", "isFraud"}
ALLOWED_TYPES = {"CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"}
IN_PROCESS_BASE_URL = "http://testserver"
DEFAULT_TIMEOUT_S = 15.0
#: Statuses where the request may be retried with the identical payload: rate limited, a
#: gateway/backend outage, or ``503`` for a concurrent duplicate still in flight.
TRANSIENT_HTTP_STATUSES = frozenset({429, 502, 503, 504})
#: Committed synthetic fixture (not PaySim data) for deterministic, network-free CI runs.
FIXTURE_PATH = (
    Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "paysim_preauth_fixture.csv"
)


def tokenise(value: str, key: bytes) -> str:
    return hmac.new(key, value.encode("utf-8"), hashlib.sha256).hexdigest()[:32]


def finite_number(row: dict[str, str], field: str, line: int) -> float:
    """Parse a money cell with the data-quality gate's grammar (``fraud_engine.paysim_fields``)."""
    try:
        return parse_money(row.get(field), field)
    except FieldFormatError as exc:
        raise ValueError(f"line {line}: invalid {field}: {exc.reason}") from exc


def build_request(row: dict[str, str], row_number: int, key: bytes) -> dict[str, Any]:
    # Same grammar as the gate: "+5", " 5", "1_0" or non-ASCII digits are refused here too,
    # so a file that passed `make audit-paysim` is read the same way by the replay.
    try:
        step = parse_step(row.get("step"))
    except FieldFormatError as exc:
        raise ValueError(f"line {row_number}: invalid step: {exc.reason}") from exc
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


class TransientScoringError(RuntimeError):
    """The scoring call failed in a way that may not be final.

    The request may or may not have been processed (a timeout or lost connection can hide a
    committed result), so it is only safe to resend the *identical* payload with the same
    ``transaction_id``: the API's idempotency then replays the original result instead of
    recording velocity twice.
    """


@dataclass(frozen=True)
class RetryPolicy:
    """Bounded retries for :class:`TransientScoringError`, with exponential backoff."""

    max_attempts: int = 3
    backoff_s: float = 0.5

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if not math.isfinite(self.backoff_s) or self.backoff_s < 0:
            raise ValueError("backoff_s must be finite and non-negative")

    def delay(self, retry: int) -> float:
        """Seconds to wait before retry number ``retry`` (1-based)."""
        return float(self.backoff_s * 2 ** (retry - 1))

    def describe(self) -> dict[str, Any]:
        """The policy as recorded in the run manifest."""
        return {
            "max_attempts": self.max_attempts,
            "backoff_s": self.backoff_s,
            "retry_on": [
                *(f"HTTP {status}" for status in sorted(TRANSIENT_HTTP_STATUSES)),
                "connection error",
                "timeout",
            ],
            "resend": "identical payload and transaction_id (idempotent replay)",
            "on_exhaustion": "fail the run; no report is written",
        }


def score_with_retry(
    send: Callable[[dict[str, Any]], dict[str, Any]],
    payload: dict[str, Any],
    policy: RetryPolicy,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[dict[str, Any], int]:
    """Score ``payload``, resending it unchanged on transient failures.

    Returns the response and the number of retries it took. Any other error (``4xx``
    including ``409``, an invalid response) is final and propagates at once. When the
    attempts run out the run fails closed: a row is never skipped, because a gap would
    silently change both the velocity history and the evaluated sample.
    """
    for attempt in range(1, policy.max_attempts + 1):
        try:
            return send(payload), attempt - 1
        except TransientScoringError as exc:
            if attempt == policy.max_attempts:
                raise RuntimeError(
                    f"{payload['transaction_id']}: scoring failed after {attempt} attempt(s): {exc}"
                ) from exc
            delay = policy.delay(attempt)
            print(
                f"replay: {payload['transaction_id']}: {exc}; retry {attempt} in {delay:g}s",
                file=sys.stderr,
            )
            sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover


def post_score(
    endpoint: str,
    payload: dict[str, Any],
    api_key: str | None,
    timeout: float = DEFAULT_TIMEOUT_S,
) -> dict[str, Any]:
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
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read(1024).decode("utf-8", errors="replace")
        error = TransientScoringError if exc.code in TRANSIENT_HTTP_STATUSES else RuntimeError
        raise error(f"scoring API returned HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise TransientScoringError(f"scoring API unavailable: {exc.reason}") from exc
    except (TimeoutError, ConnectionError) as exc:
        # A read timeout or reset after the request was sent: it may have been committed.
        raise TransientScoringError(f"scoring API unavailable: {exc!r}") from exc
    return check_score_response(body)


def check_score_response(body: Any) -> dict[str, Any]:
    """Validate the fields used by evaluation before accepting a scoring response.

    A syntactically valid JSON object is not sufficient: accepting an unknown decision or
    non-finite/out-of-range score would silently corrupt the replay report.
    """
    if not isinstance(body, dict):
        raise RuntimeError("scoring API returned an invalid response")
    decision = body.get("decision")
    score = body.get("risk_score")
    model_version = body.get("model_version")
    if decision not in {"APPROVE", "REVIEW", "BLOCK"}:
        raise RuntimeError("scoring API returned an invalid decision")
    if (
        isinstance(score, bool)
        or not isinstance(score, (int, float))
        or not math.isfinite(score)
        or not 0 <= score <= 1
    ):
        raise RuntimeError("scoring API returned an invalid risk_score")
    if not isinstance(model_version, str) or not model_version.strip():
        raise RuntimeError("scoring API returned an invalid model_version")
    rule_hit_codes(body)
    return body


def rule_hit_codes(body: dict[str, Any]) -> list[str]:
    """The rule codes a scoring response says fired, in response order.

    ``rule_hits`` must be a list of objects, each with a non-empty string ``code``, and no
    code twice: the per-rule section of the report (``by_rule``) is built from it, so a
    missing or malformed list fails the run rather than reporting every rule as silent.
    """
    hits = body.get("rule_hits")
    if not isinstance(hits, list):
        raise RuntimeError("scoring API returned invalid rule_hits")
    codes: list[str] = []
    for hit in hits:
        code = hit.get("code") if isinstance(hit, dict) else None
        if not isinstance(code, str) or not code.strip():
            raise RuntimeError("scoring API returned invalid rule_hits")
        codes.append(code)
    if len(set(codes)) != len(codes):
        raise RuntimeError("scoring API returned a duplicate rule code")
    return codes


def get_rulebook(
    endpoint: str, api_key: str | None, timeout: float = DEFAULT_TIMEOUT_S
) -> list[dict[str, Any]]:
    """Fetch the served pre-authorisation rulebook (``GET /v2/rules``)."""
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        endpoint.rstrip("/") + "/v2/rules", headers=headers, method="GET"
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read())
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"rulebook endpoint returned HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"rulebook endpoint unavailable: {exc.reason}") from exc
    return check_rulebook(body)


def check_rulebook(body: Any) -> list[dict[str, Any]]:
    """Fail closed unless the rulebook is a list of rules that each carry a unique code."""
    if not isinstance(body, list) or not all(
        isinstance(rule, dict) and "code" in rule for rule in body
    ):
        raise RuntimeError("rulebook endpoint returned an invalid response")
    codes = [str(rule["code"]) for rule in body]
    if len(set(codes)) != len(codes):
        raise RuntimeError("rulebook endpoint returned a duplicate rule code")
    return body


class ReplayService(Protocol):
    """Where a replay sends its requests (the HTTP API, or an in-process app)."""

    transport: str

    def get_rulebook(self) -> list[dict[str, Any]]: ...

    def post_score(self, payload: dict[str, Any]) -> dict[str, Any]: ...


class HttpService:
    """The deployed HTTP API at ``endpoint`` (what the CLI uses without ``--in-process``)."""

    transport = "http"

    def __init__(
        self, endpoint: str, api_key: str | None, timeout: float = DEFAULT_TIMEOUT_S
    ) -> None:
        self._endpoint = endpoint
        self._api_key = api_key
        self._timeout = timeout

    def get_rulebook(self) -> list[dict[str, Any]]:
        return get_rulebook(self._endpoint, self._api_key, self._timeout)

    def post_score(self, payload: dict[str, Any]) -> dict[str, Any]:
        return post_score(self._endpoint, payload, self._api_key, self._timeout)


class InProcessService:
    """A freshly built ``create_app(Settings())`` driven through Starlette's TestClient.

    Exercises the real FastAPI application, strict ``/v2/score`` schema, velocity and
    idempotency code, with no network and no shared state: default settings (never the
    ``FRE_*`` environment), in-memory velocity and idempotency stores that start empty and
    die with the instance, no API keys. Used for the committed fixture benchmark so CI
    reproduces the report without a server or the PaySim download. Needs ``httpx`` (a dev
    dependency), so it is imported only here and never by the serving image.
    """

    transport = "in-process: fresh app, default settings, isolated in-memory state"

    def __init__(self) -> None:
        try:
            from fastapi.testclient import TestClient
        except ImportError as exc:  # pragma: no cover - httpx ships with the dev extra
            raise RuntimeError("--in-process needs httpx: pip install -e '.[dev]'") from exc
        from fraud_engine.api import create_app
        from fraud_engine.config import Settings

        self._client = TestClient(create_app(Settings()), base_url=IN_PROCESS_BASE_URL)
        self.idempotent_replays = 0

    def __enter__(self) -> InProcessService:
        self._client.__enter__()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._client.__exit__(exc_type, exc, tb)

    def get_rulebook(self) -> list[dict[str, Any]]:
        response = self._client.get("/v2/rules")
        if response.status_code != 200:
            raise RuntimeError(f"rulebook endpoint returned HTTP {response.status_code}")
        return check_rulebook(response.json())

    def post_score(self, payload: dict[str, Any]) -> dict[str, Any]:
        response = self._client.post("/v2/score", json=payload)
        if response.status_code != 200:
            detail = response.text[:1024]
            error = (
                TransientScoringError
                if response.status_code in TRANSIENT_HTTP_STATUSES
                else RuntimeError
            )
            raise error(f"scoring API returned HTTP {response.status_code}: {detail}")
        if response.headers.get("x-idempotent-replay") == "true":
            self.idempotent_replays += 1
        return check_score_response(response.json())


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
    transport: str = "http",
    retry: RetryPolicy | None = None,
    slice_steps: int = DEFAULT_SLICE_STEPS,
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
            "scoring_endpoint": "/v2/score",
            "api_key_used": api_key_used,
            "pseudonymisation": "HMAC-SHA256 truncated to 128 bits (key not recorded)",
            "random_seed": None,
            "deterministic": True,
            "transport": transport,
            "retry": (retry or RetryPolicy()).describe(),
            "slice_steps": slice_steps,
        },
        "service": {
            "rulebook_sha256": rulebook_digest(rulebook),
            "rule_codes": sorted(str(rule["code"]) for rule in rulebook),
            "model_versions": sorted(model_versions),
        },
        "code": code,
    }


def _staging_path(path: Path) -> Path:
    """A hidden sibling of ``path`` for staged writes: same directory, so the final
    ``os.replace`` is a rename on one filesystem and therefore atomic."""
    return path.with_name(f".{path.name}.{os.getpid()}.partial")


@contextmanager
def staged_output(path: Path) -> Iterator[tuple[Path, Callable[[], None]]]:
    """Stage a file next to ``path`` and put it in place only when asked to.

    Yields the staging path and ``publish``, which atomically renames it to ``path``. If the
    block raises (including ``KeyboardInterrupt``) or never publishes, the staging file is
    deleted and whatever was at ``path`` before is left untouched, so a failed replay can
    neither truncate an earlier good output nor leave a partial one behind. The staging file
    is created with mode ``x``: normal permissions, and never a silent overwrite.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = _staging_path(path)
    staging.open("x", encoding="utf-8").close()
    published = False

    def publish() -> None:
        nonlocal published
        os.replace(staging, path)
        published = True

    try:
        yield staging, publish
    finally:
        if not published:
            staging.unlink(missing_ok=True)


def check_output_paths(input_path: Path, output_path: Path, report_path: Path | None) -> None:
    """Fail before the first request if two of the replay's files are the same file.

    An event log aimed at the dataset would replace the input it was read from, and an event
    log and report on one path would leave only whichever was written last.
    """
    named = [("input", input_path), ("--output", output_path)]
    if report_path is not None:
        named.append(("--report", report_path))
    seen: dict[Path, str] = {}
    for label, path in named:
        resolved = path.resolve()
        if resolved in seen:
            raise ValueError(f"{label} and {seen[resolved]} must be different files: {path}")
        seen[resolved] = label


def render_report(report: dict[str, Any]) -> str:
    """The report exactly as the CLI writes it (and the golden fixture pins it)."""
    return json.dumps(report, indent=2) + "\n"


def evaluate(rows: list[tuple[int, int]]) -> dict[str, Any]:
    """Counts and rates for ``(label, flagged)`` rows; undefined rates are ``None``."""
    return {
        **outcome_report(rows),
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
    service: ReplayService | None = None,
    retry: RetryPolicy | None = None,
    sleep: Callable[[float], None] = time.sleep,
    baseline: AmountBaseline | None = None,
    slice_steps: int = DEFAULT_SLICE_STEPS,
    report_path: Path | None = None,
) -> dict[str, Any]:
    """Replay ``input_path`` in source order; ``service`` replaces the HTTP client.

    Outputs are all-or-nothing. The event log is written to a staging file beside
    ``output_path`` and renamed into place only after every row has been scored and the
    report computed; with ``report_path`` the report (as the CLI renders it) is staged the
    same way and renamed last, so a new report always sits beside the event log it
    describes. Any failure deletes the staging files and leaves earlier outputs untouched.

    Transient scoring failures are retried per ``retry`` (default :class:`RetryPolicy`)
    with the identical payload; how many retries a run needed is printed to stderr, not
    written to the report, so the report stays a function of the inputs alone.

    ``baseline`` is evaluated on the amounts actually sent to the API, so it sees nothing
    the served policy did not.

    ``slice_steps`` sets the width of the time windows in ``by_time_slice`` (default one
    simulated day); it only groups scored rows for the report and is validated before the
    first request, so a bad value never costs a replay.
    """
    if isinstance(slice_steps, bool) or not isinstance(slice_steps, int) or slice_steps < 1:
        raise ValueError("slice_steps must be a positive integer")
    check_output_paths(input_path, output_path, report_path)
    retry = retry or RetryPolicy()
    retries = 0

    def send(payload: dict[str, Any]) -> dict[str, Any]:
        if service:
            return service.post_score(payload)
        return post_score(endpoint, payload, api_key)

    # Pin the rulebook before the first request: a replay against an unknown policy is
    # not auditable, so an unreachable or malformed /v2/rules fails the run.
    rulebook = service.get_rulebook() if service else get_rulebook(endpoint, api_key)
    rule_order = [str(rule["code"]) for rule in rulebook]
    known_rules = set(rule_order)
    model_versions: set[str] = set()
    first_step: int | None = None
    counts: Counter[str] = Counter()
    labels_and_flags: list[tuple[int, int]] = []
    labels_by_type: dict[str, list[tuple[int, int]]] = defaultdict(list)
    scores: list[float] = []
    amounts: list[float] = []
    steps: list[int] = []
    decisions: list[str] = []
    fired_rules: list[list[str]] = []
    rows_by_type: dict[str, list[int]] = defaultdict(list)
    previous_step = -1
    with staged_output(output_path) as (staged_events, publish_events):
        with (
            input_path.open("r", newline="", encoding="utf-8") as source,
            staged_events.open("w", encoding="utf-8") as target,
        ):
            reader = csv.DictReader(source)
            fields = set(reader.fieldnames or [])
            missing = REQUIRED - fields
            if missing:
                raise ValueError(
                    f"dataset is missing required columns: {', '.join(sorted(missing))}"
                )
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
                result, attempts_retried = score_with_retry(send, payload, retry, sleep)
                retries += attempts_retried
                try:
                    label = parse_binary(row.get("isFraud"), "isFraud")
                except FieldFormatError as exc:
                    raise ValueError(f"line {row_number}: invalid isFraud: {exc.reason}") from exc
                decision = str(result["decision"]).upper()
                if decision not in {"APPROVE", "REVIEW", "BLOCK"}:
                    raise RuntimeError(f"unexpected decision {decision!r}")
                flagged = int(decision != "APPROVE")
                codes = rule_hit_codes(result)
                unknown = sorted(set(codes) - known_rules)
                if unknown:
                    # The report attributes outcomes to the pinned rulebook; a rule it does not
                    # list means the served policy changed mid-run or the rulebook is stale.
                    raise RuntimeError(
                        f"line {row_number}: scoring API fired rule(s) not in the pinned "
                        f"rulebook: {', '.join(unknown)}"
                    )
                fired_rules.append(codes)
                rows_by_type[payload["type"]].append(len(labels_and_flags))
                labels_and_flags.append((label, flagged))
                scores.append(result.get("risk_score"))  # missing: average precision rejects it
                amounts.append(payload["amount"])
                steps.append(payload["step"])
                decisions.append(decision)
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
                            "rule_codes": codes,
                            "model_version": result.get("model_version"),
                            "is_fraud": label,
                        },
                        separators=(",", ":"),
                    )
                    + "\n"
                )
        labels = [label for label, _ in labels_and_flags]
        report = evaluate(labels_and_flags)
        report["average_precision"] = ranking_quality(scores, labels)
        report["value"] = value_report(
            (label, flagged, amount)
            for (label, flagged), amount in zip(labels_and_flags, amounts, strict=True)
        )
        report["decisions"] = dict(sorted(counts.items()))
        report["by_decision"] = decision_tier_report(
            (label, decision, amount)
            for label, decision, amount in zip(labels, decisions, amounts, strict=True)
        )
        report["by_rule"] = rule_attribution_report(
            zip(labels, decisions, amounts, fired_rules, strict=True), rule_order
        )
        report["by_time_slice"] = time_slice_report(
            (
                (step, label, flagged, amount)
                for step, (label, flagged), amount in zip(
                    steps, labels_and_flags, amounts, strict=True
                )
            ),
            slice_steps,
        )
        report["operating_points"] = operating_point_report(
            (label, score, flagged, amount)
            for (label, flagged), score, amount in zip(
                labels_and_flags, scores, amounts, strict=True
            )
        )
        report["by_transaction_type"] = evaluate_by_type(labels_by_type)
        for txn_type, rows in rows_by_type.items():
            report["by_transaction_type"][txn_type]["average_precision"] = ranking_quality(
                [scores[i] for i in rows], [labels[i] for i in rows]
            )
            report["by_transaction_type"][txn_type]["value"] = value_report(
                (*labels_and_flags[i], amounts[i]) for i in rows
            )
        report["baseline_comparison"] = compare_with_baseline(
            labels=labels,
            policy_flags=[bool(flagged) for _, flagged in labels_and_flags],
            policy_scores=scores,
            amounts=amounts,
            baseline=baseline,
        )
        report["source"] = input_path.name
        report["scoring_endpoint"] = "/v2/score"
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
            transport=service.transport if service else "http",
            retry=retry,
            slice_steps=slice_steps,
        )
        if report_path is None:
            publish_events()
        else:
            with staged_output(report_path) as (staged_report, publish_report):
                staged_report.write_text(render_report(report), encoding="utf-8")
                # Events first, report last: a new report is the commit marker for the
                # event log beside it.
                publish_events()
                publish_report()
    if retries:
        print(f"replay: {retries} transient failure(s) retried", file=sys.stderr)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv",
        type=Path,
        nargs="?",
        help="PaySim CSV (keep the raw dataset out of Git); with --in-process, defaults to "
        "the committed synthetic fixture",
    )
    parser.add_argument("--endpoint", default=os.getenv("FRE_API_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/preauth-replay.jsonl"))
    parser.add_argument("--report", type=Path, default=Path("artifacts/preauth-replay-report.json"))
    parser.add_argument(
        "--limit", type=int, help="Optional deterministic row limit for smoke tests"
    )
    parser.add_argument(
        "--in-process",
        action="store_true",
        help="Score against a fresh in-process app (isolated in-memory state, no server, "
        "ignores --endpoint and FRE_API_KEY) instead of the HTTP API",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_S,
        help="Per-request HTTP timeout in seconds (default: %(default)s)",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=RetryPolicy.max_attempts,
        help="Attempts per transaction on a transient failure (429/502/503/504, connection "
        "error, timeout), resending the identical payload (default: %(default)s)",
    )
    parser.add_argument(
        "--retry-backoff",
        type=float,
        default=RetryPolicy.backoff_s,
        help="Seconds before the first retry, doubling each time (default: %(default)s)",
    )
    parser.add_argument(
        "--baseline-amount",
        type=float,
        default=DEFAULT_AMOUNT_THRESHOLD,
        help="Amount at or above which the comparison baseline flags a payment; fix it "
        "before looking at results (default: %(default)s)",
    )
    parser.add_argument(
        "--slice-steps",
        type=int,
        default=DEFAULT_SLICE_STEPS,
        help="Width in steps of each time window in the report's by_time_slice section "
        "(default: %(default)s, one simulated day)",
    )
    parser.add_argument(
        "--code-revision",
        help="Record this revision in the manifest instead of asking git (e.g. in CI exports)",
    )
    args = parser.parse_args()
    if args.csv is None:
        if not args.in_process:
            parser.error("the PaySim CSV path is required unless --in-process is given")
        args.csv = FIXTURE_PATH
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.slice_steps < 1:
        parser.error("--slice-steps must be positive")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive")
    try:
        retry = RetryPolicy(args.max_attempts, args.retry_backoff)
    except ValueError as exc:
        parser.error(f"invalid retry policy: {exc}")
    try:
        baseline = AmountBaseline(args.baseline_amount)
    except ValueError as exc:
        parser.error(str(exc))
    key = os.getenv("FRE_REPLAY_HMAC_KEY")
    if not key or len(key) < 32:
        parser.error("FRE_REPLAY_HMAC_KEY must be set to at least 32 characters")
    code = {"revision": args.code_revision, "dirty": None} if args.code_revision else None
    try:
        if args.in_process:
            with InProcessService() as service:
                # No host to record: the endpoint is just the route, "/v2/score".
                report = run(
                    args.csv,
                    args.output,
                    "",
                    None,
                    key.encode(),
                    args.limit,
                    code,
                    service=service,
                    retry=retry,
                    baseline=baseline,
                    slice_steps=args.slice_steps,
                    report_path=args.report,
                )
        else:
            api_key = os.getenv("FRE_API_KEY")
            report = run(
                args.csv,
                args.output,
                args.endpoint,
                api_key,
                key.encode(),
                args.limit,
                code,
                service=HttpService(args.endpoint, api_key, args.timeout),
                retry=retry,
                baseline=baseline,
                slice_steps=args.slice_steps,
                report_path=args.report,
            )
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"replay failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    print(render_report(report), end="")


if __name__ == "__main__":
    main()
