"""Runtime configuration, read from environment variables (prefix ``FRE_``).

Configuration fails fast and says where: a value that does not parse raises
:class:`ConfigError` naming the variable (``FRE_MAX_BATCH_SIZE='1.5' is not an integer``),
and every range check runs once in :class:`Settings` at startup, never per request.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field

from .artifacts import normalize_sha256
from .auth import parse_keys, validate_keys
from .limits import DEFAULT_MAX_BODY_BYTES, MIN_MAX_BODY_BYTES


class ConfigError(ValueError):
    """An ``FRE_*`` environment variable holds a value that cannot be parsed.

    A subclass of :class:`ValueError`, so callers that already treat invalid settings as a
    ``ValueError`` keep working; the message names the variable so an operator can fix the
    deployment without reading a traceback.
    """


_MAX_ECHO = 64  # longest raw value repeated in an error message


def _echo(raw: str) -> str:
    """The offending raw value for an error message, truncated so a pasted blob can't
    flood the log."""
    return repr(raw if len(raw) <= _MAX_ECHO else raw[:_MAX_ECHO] + "...")


def _float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        raise ConfigError(f"{name}={_echo(raw)} is not a number") from None


def _int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        raise ConfigError(f"{name}={_echo(raw)} is not an integer") from None


VELOCITY_BACKENDS = frozenset({"memory", "redis"})
IDEMPOTENCY_BACKENDS = frozenset({"memory", "redis"})
REDIS_VELOCITY_ATOMIC_MODES = frozenset({"lua", "watch"})
EXPLAIN_MODES = frozenset({"all", "flagged"})
SCORE_EXECUTION_MODES = frozenset({"async", "auto", "inline", "threadpool"})
# FRE_REVISION: the Git commit the running image was built from, reported on /ready so a
# deploy can verify which revision is actually serving (scripts/wait_for_revision.py).
REVISION_PATTERN = re.compile(r"[0-9a-f]{7,64}")


@dataclass(frozen=True)
class Settings:
    """Engine settings.

    Attributes:
        review_threshold: score at/above which a transaction is sent to manual review.
        block_threshold: score at/above which a transaction is blocked.
        model_path: optional path to a trained baseline model artifact (JSON).
            When unset, the engine runs in rules-only mode.
        model_weight: blend weight of the model probability vs. the rules score (0-1).
        rules_floor: makes the rules a hard floor under the blend (0-1): the final score
            is never below ``rules_floor * rules_score``. ``0`` (default) disables it;
            ``1`` means the model can never pull a score below the rules-only score.
        velocity_window_steps: look-back window for velocity features, in PaySim
            steps (1 step = 1 simulated hour).
        high_amount_threshold: amount at/above which the high-amount rules fire (v1 R003,
            v2 P002). Must be finite and >= 0: ``nan`` would silently disable R003 and make
            every ``/v2/score`` request fail, so it is refused at startup instead.
        max_batch_size: maximum transactions accepted by the batch endpoint.
        max_body_bytes: maximum HTTP request body size in bytes, enforced before any JSON
            is parsed (``413`` above it). Must fit a full batch of ``max_batch_size``
            transactions (about 300 bytes each as JSON).
        velocity_backend: ``memory`` (per-process, default) or ``redis`` (shared across
            replicas; requires the ``redis`` extra).
        redis_url: connection URL used when ``velocity_backend == "redis"``.
        redis_key_prefix: namespace for velocity keys in Redis.
        redis_velocity_atomic: how the ``redis`` velocity backend makes read-then-write
            atomic: ``lua`` (default; one server-side script call per event, no retries)
            or ``watch`` (optimistic ``WATCH``/``MULTI`` with bounded retries, for servers
            where Lua scripting is disabled).
        score_reference_path: optional training-time score reference (JSON) for drift
            monitoring. When set, ``/metrics`` exports ``fre_score_psi``.
        feature_reference_path: optional training-time per-feature reference (JSON).
            When set, ``/metrics`` exports ``fre_feature_psi{feature=...}`` for every
            model input.
        drift_window: number of most recent live scores (and feature vectors) compared
            with the references.
        drift_min_samples: live observations needed before PSI is reported.
        shadow_model_path: optional path to a candidate model artifact scored in *shadow*
            mode: it sees exactly the same point-in-time features as the primary path,
            but its score never changes the API response, the decision or the velocity
            state. Only aggregate agreement metrics are exported.
        label_pending_capacity: served decisions (with a ``transaction_id``) kept in memory
            awaiting a delayed label via ``POST /v1/labels``. ``0`` disables label tracking.
        label_window: most recent labelled outcomes used for rolling precision/recall.
        feedback_log_path: optional JSONL file. When set, every label that joins a served
            decision appends ``(served features, label)`` there for offline retraining
            (see :mod:`fraud_engine.feedback`). Requires label tracking to be enabled.
        idempotency_capacity: most recent ``transaction_id`` results kept so a retried
            request gets its original decision without re-recording velocity (see
            :mod:`fraud_engine.idempotency`). ``0`` disables idempotent replay (for either
            backend). Only bounds the ``memory`` backend; Redis entries expire by TTL.
        idempotency_backend: ``memory`` (per replica, default) or ``redis`` (claims and
            results shared across replicas via ``redis_url``, so a retry that lands on
            another replica also replays; requires the ``redis`` extra).
        idempotency_ttl_seconds: how long the ``redis`` backend keeps a completed result.
        idempotency_key_prefix: namespace for idempotency keys in Redis.
        api_keys: keys accepted on the ``/v1/*`` scoring endpoints (see
            :mod:`fraud_engine.auth`). Empty (default) leaves them unauthenticated.
        label_api_keys: keys accepted on ``POST /v1/labels``. Empty falls back to
            ``api_keys``. Both are excluded from ``repr`` so they never reach a log.
        model_sha256: optional pinned SHA-256 of the ``model_path`` file. When set, the
            engine refuses to start if the artifact's digest differs (see
            :mod:`fraud_engine.artifacts`). Stored lower-cased without a ``sha256:`` prefix.
        shadow_model_sha256: the same pin for ``shadow_model_path``.
        explain_mode: when model explanations (``top_features`` and the ``MODEL:``
            reasons) are computed. ``all`` (default) explains every scored transaction.
            ``flagged`` explains only ``REVIEW`` / ``BLOCK`` decisions: approvals get the
            identical score and decision with an empty ``top_features``. With a
            gradient-boosted model, TreeSHAP is >99% of engine time, so ``flagged`` makes
            approvals roughly 100x cheaper to score.
        score_execution: where ``POST /v1/score`` runs the engine. ``inline`` scores on
            the event loop (no worker-thread hop), which is only safe when every backend is
            in memory; ``threadpool`` offloads to Starlette's worker pool (the classic
            sync-endpoint behaviour, required for network backends such as Redis).
            ``auto`` (default) picks ``inline`` when the velocity store and idempotency
            store are both in memory, and ``threadpool`` otherwise. ``async`` (opt-in) awaits
            the Redis velocity round trip on the loop with an ``redis.asyncio`` client; it
            requires ``velocity_backend == "redis"`` and an in-memory (or disabled)
            idempotency store. See :mod:`fraud_engine.execution`.
        ready_timeout_s: upper bound, in seconds, on each dependency ping made by
            ``GET /ready``. A backend that doesn't answer in time is reported as
            ``error: TimeoutError`` (``503``) instead of hanging the probe.
        revision: Git commit SHA the running image was built from (``FRE_REVISION``; the
            Dockerfile bakes it in from the ``GIT_SHA`` build arg). Reported on ``/ready``
            so CD can wait until the deployed commit is actually serving instead of
            health-checking the previous revision mid-rollout. 7-64 hex characters,
            normalised to lowercase; ``None`` (unset) reports ``null``.
    """

    review_threshold: float = 0.5
    block_threshold: float = 0.8
    model_path: str | None = None
    model_weight: float = 0.6
    rules_floor: float = 0.0
    velocity_window_steps: int = 24
    high_amount_threshold: float = 200_000.0
    max_batch_size: int = 1000
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES
    environment: str = field(default="local")
    velocity_backend: str = "memory"
    redis_url: str = "redis://localhost:6379/0"
    redis_key_prefix: str = "fre:velocity"
    redis_velocity_atomic: str = "lua"
    score_reference_path: str | None = None
    feature_reference_path: str | None = None
    drift_window: int = 5000
    drift_min_samples: int = 500
    shadow_model_path: str | None = None
    label_pending_capacity: int = 100_000
    label_window: int = 5000
    feedback_log_path: str | None = None
    idempotency_capacity: int = 100_000
    idempotency_backend: str = "memory"
    idempotency_ttl_seconds: int = 86_400
    idempotency_key_prefix: str = "fre:idempotency"
    api_keys: tuple[str, ...] = field(default=(), repr=False)
    label_api_keys: tuple[str, ...] = field(default=(), repr=False)
    model_sha256: str | None = None
    shadow_model_sha256: str | None = None
    explain_mode: str = "all"
    score_execution: str = "auto"
    ready_timeout_s: float = 2.0
    revision: str | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.review_threshold <= self.block_threshold <= 1.0:
            raise ValueError("Require 0 <= review_threshold <= block_threshold <= 1")
        if not 0.0 <= self.model_weight <= 1.0:
            raise ValueError("model_weight must be between 0 and 1")
        if not 0.0 <= self.rules_floor <= 1.0:  # also rejects NaN
            raise ValueError("rules_floor must be between 0 and 1")
        if not (math.isfinite(self.high_amount_threshold) and self.high_amount_threshold >= 0):
            raise ValueError("high_amount_threshold must be finite and >= 0")
        if self.velocity_window_steps < 1:
            raise ValueError("velocity_window_steps must be >= 1")
        if self.max_batch_size < 1:
            raise ValueError("max_batch_size must be >= 1")
        if self.max_body_bytes < MIN_MAX_BODY_BYTES:
            raise ValueError(f"max_body_bytes must be >= {MIN_MAX_BODY_BYTES}")
        if self.velocity_backend not in VELOCITY_BACKENDS:
            raise ValueError(f"velocity_backend must be one of {sorted(VELOCITY_BACKENDS)}")
        if not self.redis_key_prefix:
            raise ValueError("redis_key_prefix must be non-empty")
        if self.redis_velocity_atomic not in REDIS_VELOCITY_ATOMIC_MODES:
            raise ValueError(
                f"redis_velocity_atomic must be one of {sorted(REDIS_VELOCITY_ATOMIC_MODES)}"
            )
        if self.drift_window < 1:
            raise ValueError("drift_window must be >= 1")
        if not 1 <= self.drift_min_samples <= self.drift_window:
            raise ValueError("drift_min_samples must be between 1 and drift_window")
        if self.label_pending_capacity < 0:
            raise ValueError("label_pending_capacity must be >= 0")
        if self.label_window < 1:
            raise ValueError("label_window must be >= 1")
        if self.feedback_log_path and self.label_pending_capacity == 0:
            raise ValueError("feedback_log_path requires label_pending_capacity > 0")
        if self.idempotency_capacity < 0:
            raise ValueError("idempotency_capacity must be >= 0")
        if self.idempotency_backend not in IDEMPOTENCY_BACKENDS:
            raise ValueError(f"idempotency_backend must be one of {sorted(IDEMPOTENCY_BACKENDS)}")
        if self.idempotency_ttl_seconds < 1:
            raise ValueError("idempotency_ttl_seconds must be >= 1")
        if not self.idempotency_key_prefix:
            raise ValueError("idempotency_key_prefix must be non-empty")
        if (
            self.idempotency_backend == "redis"
            and self.velocity_backend == "redis"
            and self.idempotency_key_prefix == self.redis_key_prefix
        ):
            raise ValueError("idempotency_key_prefix must differ from redis_key_prefix")
        if self.explain_mode not in EXPLAIN_MODES:
            raise ValueError(f"explain_mode must be one of {sorted(EXPLAIN_MODES)}")
        if self.score_execution not in SCORE_EXECUTION_MODES:
            raise ValueError(f"score_execution must be one of {sorted(SCORE_EXECUTION_MODES)}")
        if not (math.isfinite(self.ready_timeout_s) and self.ready_timeout_s > 0):
            raise ValueError("ready_timeout_s must be a finite number > 0")
        if self.revision is not None:
            revision = self.revision.strip().lower()
            if not REVISION_PATTERN.fullmatch(revision):
                raise ValueError(
                    "revision (FRE_REVISION) must be a 7-64 character hex Git commit SHA"
                )
            object.__setattr__(self, "revision", revision)  # frozen dataclass
        validate_keys("api_keys", self.api_keys)
        validate_keys("label_api_keys", self.label_api_keys)
        self._check_pin("model_sha256", "model_path")
        self._check_pin("shadow_model_sha256", "shadow_model_path")

    def _check_pin(self, pin_field: str, path_field: str) -> None:
        pin = getattr(self, pin_field)
        if pin is None:
            return
        if not getattr(self, path_field):
            raise ValueError(f"{pin_field} requires {path_field}")
        try:
            normalized = normalize_sha256(pin)
        except ValueError as exc:
            raise ValueError(f"{pin_field}: {exc}") from None
        object.__setattr__(self, pin_field, normalized)  # frozen dataclass

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            review_threshold=_float("FRE_REVIEW_THRESHOLD", 0.5),
            block_threshold=_float("FRE_BLOCK_THRESHOLD", 0.8),
            model_path=os.getenv("FRE_MODEL_PATH") or None,
            model_weight=_float("FRE_MODEL_WEIGHT", 0.6),
            rules_floor=_float("FRE_RULES_FLOOR", 0.0),
            velocity_window_steps=_int("FRE_VELOCITY_WINDOW_STEPS", 24),
            high_amount_threshold=_float("FRE_HIGH_AMOUNT_THRESHOLD", 200_000.0),
            max_batch_size=_int("FRE_MAX_BATCH_SIZE", 1000),
            max_body_bytes=_int("FRE_MAX_BODY_BYTES", DEFAULT_MAX_BODY_BYTES),
            environment=os.getenv("FRE_ENVIRONMENT", "local"),
            velocity_backend=(os.getenv("FRE_VELOCITY_BACKEND") or "memory").strip().lower(),
            redis_url=os.getenv("FRE_REDIS_URL") or "redis://localhost:6379/0",
            redis_key_prefix=os.getenv("FRE_REDIS_KEY_PREFIX") or "fre:velocity",
            redis_velocity_atomic=(os.getenv("FRE_REDIS_VELOCITY_ATOMIC") or "lua").strip().lower(),
            score_reference_path=os.getenv("FRE_SCORE_REFERENCE_PATH") or None,
            feature_reference_path=os.getenv("FRE_FEATURE_REFERENCE_PATH") or None,
            drift_window=_int("FRE_DRIFT_WINDOW", 5000),
            drift_min_samples=_int("FRE_DRIFT_MIN_SAMPLES", 500),
            shadow_model_path=os.getenv("FRE_SHADOW_MODEL_PATH") or None,
            label_pending_capacity=_int("FRE_LABEL_PENDING_CAPACITY", 100_000),
            label_window=_int("FRE_LABEL_WINDOW", 5000),
            feedback_log_path=os.getenv("FRE_FEEDBACK_LOG_PATH") or None,
            idempotency_capacity=_int("FRE_IDEMPOTENCY_CAPACITY", 100_000),
            idempotency_backend=(os.getenv("FRE_IDEMPOTENCY_BACKEND") or "memory").strip().lower(),
            idempotency_ttl_seconds=_int("FRE_IDEMPOTENCY_TTL_SECONDS", 86_400),
            idempotency_key_prefix=os.getenv("FRE_IDEMPOTENCY_KEY_PREFIX") or "fre:idempotency",
            api_keys=parse_keys(os.getenv("FRE_API_KEYS")),
            label_api_keys=parse_keys(os.getenv("FRE_LABEL_API_KEYS")),
            model_sha256=os.getenv("FRE_MODEL_SHA256") or None,
            shadow_model_sha256=os.getenv("FRE_SHADOW_MODEL_SHA256") or None,
            explain_mode=(os.getenv("FRE_EXPLAIN_MODE") or "all").strip().lower(),
            score_execution=(os.getenv("FRE_SCORE_EXECUTION") or "auto").strip().lower(),
            ready_timeout_s=_float("FRE_READY_TIMEOUT_S", 2.0),
            revision=(os.getenv("FRE_REVISION") or "").strip() or None,
        )
