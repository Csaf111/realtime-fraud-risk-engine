"""Minimal, dependency-free Prometheus-style metrics.

Besides request counts and latency, the engine exports two monitoring signals that are the
raw material for drift detection:

* ``fre_rule_hits_total{rule="R00x"}``: how often each rule fired. Divided by
  ``fre_scored_total`` it gives a per-rule hit rate; a sudden change in a rule's hit rate is
  usually the first sign of an upstream data change or a new attack pattern.
* ``fre_risk_score``: a histogram of final risk scores, so the score distribution can be
  compared over time (for example a PSI against the training window) in Prometheus/Grafana.

When a shadow model is configured (``FRE_SHADOW_MODEL_PATH``), ``fre_shadow_*`` series
compare what the candidate *would* have decided against the live decision, so a new model
can be judged on real traffic before it is promoted.

Only rule codes, decisions and scores are recorded. Nothing about the transaction itself (accounts,
amounts) is ever exported as a label, which keeps metric cardinality bounded and avoids
leaking customer data into the monitoring stack.

When a :class:`~fraud_engine.drift.DriftMonitor` is attached (``FRE_SCORE_REFERENCE_PATH``),
``fre_score_psi`` reports the PSI of the last ``FRE_DRIFT_WINDOW`` scores against the
training-time score reference. When a
:class:`~fraud_engine.feature_drift.FeatureDriftMonitor` is attached
(``FRE_FEATURE_REFERENCE_PATH``), ``fre_feature_psi{feature="..."}`` reports one PSI per model
input, so a score shift can be traced to the input that moved. Its labels are the fixed
``FEATURE_NAMES``, never values.

When an :class:`~fraud_engine.outcomes.OutcomeTracker` is attached, ``fre_label_*`` series
report how served decisions fared once their delayed fraud labels arrived.

When the in-memory :class:`~fraud_engine.state.VelocityStore` is attached,
``fre_velocity_keys`` (live account keys) and ``fre_velocity_evicted_keys_total`` (idle keys
dropped once their events left the window) show that velocity state stays bounded. The
Redis backend is not polled here: counting its keys needs a ``SCAN``, which is too expensive
to run on every scrape (its keys expire through ``ttl_seconds`` instead).

When an idempotency store (:class:`~fraud_engine.idempotency.IdempotencyCache` or the
shared :class:`~fraud_engine.idempotency_redis.RedisIdempotencyStore`) is attached,
``fre_idempotent_replays_total`` counts retried ``transaction_id`` requests answered from the
cache. Replays are *not* re-observed in the decision, score or drift series, so retries
can't skew them.

When API-key authentication is enabled (``FRE_API_KEYS`` / ``FRE_LABEL_API_KEYS``),
``fre_auth_failures_total{scope, reason}`` counts rejected ``/v1`` requests. Keys are never
exported.

The API attaches an :class:`~fraud_engine.http_metrics.HttpMetrics`, which adds
``fre_http_responses_total{route, status}`` and ``fre_http_request_duration_ms{route}`` for
every HTTP response, including the ones rejected before a handler runs (see
:mod:`fraud_engine.http_metrics`).
"""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Iterable

from .auth import ApiKeyAuth
from .drift import SCORE_BUCKETS, DriftMonitor
from .feature_drift import FeatureDriftMonitor
from .http_metrics import HttpMetrics
from .idempotency import IdempotencyBackend
from .outcomes import OutcomeTracker
from .state import VelocityStore

__all__ = ["SCORE_BUCKETS", "Metrics"]

_BUCKETS_MS = (1, 2, 5, 10, 25, 50, 100, 250)


class Metrics:
    def __init__(
        self,
        drift: DriftMonitor | None = None,
        feature_drift: FeatureDriftMonitor | None = None,
        outcomes: OutcomeTracker | None = None,
        velocity: VelocityStore | None = None,
        idempotency: IdempotencyBackend | None = None,
        auth: ApiKeyAuth | None = None,
        http: HttpMetrics | None = None,
    ) -> None:
        self.drift = drift
        self.http = http
        self.auth = auth
        self.idempotency = idempotency
        self.velocity = velocity
        self.outcomes = outcomes
        self.feature_drift = feature_drift
        self._lock = threading.Lock()
        self.decisions: Counter[str] = Counter()
        self.requests: Counter[str] = Counter()
        self.latency_buckets: Counter[float] = Counter()
        self.latency_sum = 0.0
        self.latency_count = 0
        self.rule_hits: Counter[str] = Counter()
        self.score_buckets: Counter[float] = Counter()
        self.score_sum = 0.0
        self.score_count = 0
        self.shadow_scored = 0
        self.shadow_errors = 0
        self.shadow_decisions: Counter[str] = Counter()
        self.shadow_disagreements: Counter[tuple[str, str]] = Counter()
        self.shadow_abs_delta_sum = 0.0
        self.shadow_latency_sum = 0.0

    def observe(
        self,
        decision: str,
        latency_ms: float,
        risk_score: float | None = None,
        rule_codes: Iterable[str] = (),
    ) -> None:
        """Record one scored transaction.

        ``risk_score`` and ``rule_codes`` are optional so callers that only track latency
        keep working; when given, they feed the score histogram and per-rule hit counters.
        """
        with self._lock:
            self.decisions[decision] += 1
            for code in set(rule_codes):
                self.rule_hits[code] += 1
            if risk_score is not None:
                self.score_sum += risk_score
                self.score_count += 1
                for sb in SCORE_BUCKETS:
                    if risk_score <= sb:
                        self.score_buckets[sb] += 1
                if self.drift is not None:
                    self.drift.observe(risk_score)
            self.latency_sum += latency_ms
            self.latency_count += 1
            for b in _BUCKETS_MS:
                if latency_ms <= b:
                    self.latency_buckets[b] += 1

    def observe_shadow(
        self,
        primary_decision: str,
        primary_score: float,
        shadow_decision: str | None,
        shadow_score: float | None,
        latency_ms: float,
    ) -> None:
        """Record one shadow comparison. ``shadow_decision`` is ``None`` if the shadow failed."""
        with self._lock:
            self.shadow_latency_sum += latency_ms
            if shadow_decision is None or shadow_score is None:
                self.shadow_errors += 1
                return
            self.shadow_scored += 1
            self.shadow_decisions[shadow_decision] += 1
            self.shadow_abs_delta_sum += abs(shadow_score - primary_score)
            if shadow_decision != primary_decision:
                self.shadow_disagreements[(primary_decision, shadow_decision)] += 1

    def request(self, endpoint: str) -> None:
        with self._lock:
            self.requests[endpoint] += 1

    def render(self) -> str:
        with self._lock:
            lines = [
                "# HELP fre_requests_total Requests by endpoint.",
                "# TYPE fre_requests_total counter",
            ]
            lines += [
                f'fre_requests_total{{endpoint="{k}"}} {v}'
                for k, v in sorted(self.requests.items())
            ]
            lines += [
                "# HELP fre_decisions_total Scoring decisions by outcome.",
                "# TYPE fre_decisions_total counter",
            ]
            lines += [
                f'fre_decisions_total{{decision="{k}"}} {v}'
                for k, v in sorted(self.decisions.items())
            ]
            lines += [
                "# HELP fre_scoring_latency_ms Engine scoring latency in milliseconds.",
                "# TYPE fre_scoring_latency_ms histogram",
            ]
            lines += [
                f'fre_scoring_latency_ms_bucket{{le="{b}"}} {self.latency_buckets[b]}'
                for b in _BUCKETS_MS
            ]
            lines += [
                f'fre_scoring_latency_ms_bucket{{le="+Inf"}} {self.latency_count}',
                f"fre_scoring_latency_ms_sum {self.latency_sum:.3f}",
                f"fre_scoring_latency_ms_count {self.latency_count}",
                "# HELP fre_scored_total Transactions scored (denominator for rule hit rates).",
                "# TYPE fre_scored_total counter",
                f"fre_scored_total {self.latency_count}",
                "# HELP fre_rule_hits_total Times each rule fired.",
                "# TYPE fre_rule_hits_total counter",
            ]
            lines += [
                f'fre_rule_hits_total{{rule="{k}"}} {v}' for k, v in sorted(self.rule_hits.items())
            ]
            lines += [
                "# HELP fre_risk_score Distribution of final risk scores (for drift monitoring).",
                "# TYPE fre_risk_score histogram",
            ]
            lines += [
                f'fre_risk_score_bucket{{le="{b}"}} {self.score_buckets[b]}' for b in SCORE_BUCKETS
            ]
            lines += [
                f'fre_risk_score_bucket{{le="+Inf"}} {self.score_count}',
                f"fre_risk_score_sum {self.score_sum:.6f}",
                f"fre_risk_score_count {self.score_count}",
            ]
            if self.drift is not None:
                lines += self._render_drift(self.drift)
            if self.feature_drift is not None:
                lines += self._render_feature_drift(self.feature_drift)
            if self.shadow_scored or self.shadow_errors:
                lines += self._render_shadow()
            if self.outcomes is not None and self.outcomes.enabled:
                lines += self.outcomes.render()
        if self.velocity is not None:
            # Read outside the metrics lock: the store has its own lock.
            lines += self._render_velocity(self.velocity)
        if self.idempotency is not None:
            lines += self.idempotency.render()
        if self.auth is not None and self.auth.any_enabled:
            lines += self.auth.render()
        if self.http is not None:
            lines += self.http.render()
        return "\n".join(lines) + "\n"

    @staticmethod
    def _render_velocity(store: VelocityStore) -> list[str]:
        return [
            "# HELP fre_velocity_keys Account keys held by the in-memory velocity store.",
            "# TYPE fre_velocity_keys gauge",
            f"fre_velocity_keys {len(store)}",
            "# HELP fre_velocity_evicted_keys_total Idle velocity keys evicted after leaving "
            "the window.",
            "# TYPE fre_velocity_evicted_keys_total counter",
            f"fre_velocity_evicted_keys_total {store.evicted_keys}",
        ]

    def _render_shadow(self) -> list[str]:
        lines = [
            "# HELP fre_shadow_scored_total Transactions the shadow model scored successfully.",
            "# TYPE fre_shadow_scored_total counter",
            f"fre_shadow_scored_total {self.shadow_scored}",
            "# HELP fre_shadow_errors_total Shadow scoring failures (primary unaffected).",
            "# TYPE fre_shadow_errors_total counter",
            f"fre_shadow_errors_total {self.shadow_errors}",
            "# HELP fre_shadow_decisions_total Decisions the shadow model would have made.",
            "# TYPE fre_shadow_decisions_total counter",
        ]
        lines += [
            f'fre_shadow_decisions_total{{decision="{k}"}} {v}'
            for k, v in sorted(self.shadow_decisions.items())
        ]
        lines += [
            "# HELP fre_shadow_disagreements_total Live vs shadow decision mismatches.",
            "# TYPE fre_shadow_disagreements_total counter",
        ]
        lines += [
            f'fre_shadow_disagreements_total{{primary="{p}",shadow="{s}"}} {v}'
            for (p, s), v in sorted(self.shadow_disagreements.items())
        ]
        lines += [
            "# HELP fre_shadow_abs_score_delta_sum Sum of |shadow - live| risk score.",
            "# TYPE fre_shadow_abs_score_delta_sum counter",
            f"fre_shadow_abs_score_delta_sum {self.shadow_abs_delta_sum:.6f}",
            "# HELP fre_shadow_latency_ms_sum Total extra latency spent on shadow scoring.",
            "# TYPE fre_shadow_latency_ms_sum counter",
            f"fre_shadow_latency_ms_sum {self.shadow_latency_sum:.3f}",
        ]
        return lines

    @staticmethod
    def _render_drift(drift: DriftMonitor) -> list[str]:
        lines = [
            "# HELP fre_score_drift_window_count Live scores in the drift window.",
            "# TYPE fre_score_drift_window_count gauge",
            f"fre_score_drift_window_count {drift.count}",
        ]
        value = drift.psi()
        if value is not None:  # omitted until min_samples scores have been seen
            lines += [
                "# HELP fre_score_psi PSI of live risk scores vs the training score reference.",
                "# TYPE fre_score_psi gauge",
                f"fre_score_psi {value:.6f}",
            ]
        return lines

    @staticmethod
    def _render_feature_drift(fd: FeatureDriftMonitor) -> list[str]:
        lines = [
            "# HELP fre_feature_drift_window_count Feature vectors in the feature drift window.",
            "# TYPE fre_feature_drift_window_count gauge",
            f"fre_feature_drift_window_count {fd.count}",
            "# HELP fre_feature_drift_skipped_total Feature vectors skipped (non-finite values).",
            "# TYPE fre_feature_drift_skipped_total counter",
            f"fre_feature_drift_skipped_total {fd.skipped}",
        ]
        values = fd.psi()
        if values is not None:  # omitted until min_samples observations have been seen
            lines += [
                "# HELP fre_feature_psi PSI of each live model input vs the training reference.",
                "# TYPE fre_feature_psi gauge",
            ]
            lines += [f'fre_feature_psi{{feature="{k}"}} {v:.6f}' for k, v in values.items()]
        return lines
