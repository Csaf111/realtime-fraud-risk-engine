# realtime-fraud-risk-engine

[![CI](https://github.com/Csaf111/realtime-fraud-risk-engine/actions/workflows/ci.yml/badge.svg?branch=v1)](https://github.com/Csaf111/realtime-fraud-risk-engine/actions/workflows/ci.yml)
[![CD](https://github.com/Csaf111/realtime-fraud-risk-engine/actions/workflows/cd.yml/badge.svg)](https://github.com/Csaf111/realtime-fraud-risk-engine/actions/workflows/cd.yml)
![Python](https://img.shields.io/badge/python-3.11%20|%203.12%20|%203.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A real-time fraud risk scoring API that **explains every decision**. Send it a
mobile-money transaction and it returns a risk score, an `APPROVE` / `REVIEW` / `BLOCK`
decision, and the reasons behind it.

## Start here

**What to look at in two minutes:** how a transaction becomes a decision (diagram), what the
committed benchmarks produce (table), and what those numbers do *not* show (below the table).

```mermaid
flowchart LR
    client["Payment / wallet<br/>service"]
    topic[["Kafka topic<br/>or JSONL"]]

    subgraph serve["Online scoring"]
        api["FastAPI<br/>auth · body limit · strict schemas"]
        stream["Stream consumer<br/>fraud_engine.stream"]
        idem[("Idempotency store<br/>in-memory or Redis")]
        vel[("Velocity store<br/>in-memory or Redis")]
        v1["v1 RiskEngine (retrospective)<br/>17 features · rules R001–R008<br/>+ optional LR / GBT model"]
        v2["v2 pre-authorisation<br/>rules P001–P006 only"]
        decision(["APPROVE / REVIEW / BLOCK<br/>+ reason codes"])
    end

    subgraph offline["Offline, leakage-safe"]
        data[("PaySim CSV or<br/>synthetic data")]
        audit["Data-quality gate<br/>schema · rows · SHA-256 pin"]
        train["Train + evaluate<br/>time split with embargo"]
        artifact[("Model + drift references<br/>optional SHA-256 pin")]
        replay["v2 replay vs amount baseline<br/>report + run manifest"]
        gate["Promotion gate<br/>candidate vs live"]
    end

    subgraph monitor["Monitoring"]
        metrics["/metrics + stream textfile<br/>latency · rule hits · PSI drift<br/>shadow · label precision / recall"]
        prom["Prometheus"]
        feedback[("Feedback log<br/>served features + label")]
    end

    subgraph delivery["Delivery"]
        cd["CD: image@digest built from commit<br/>deploy hook → smoke test"]
    end

    client -- "POST /v1/score<br/>POST /v2/score" --> api
    client -. "POST /v1/labels (delayed)" .-> api
    api <-- "claim / replay<br/>transaction_id" --> idem
    api --> v1
    api --> v2
    topic --> stream --> v1
    stream <--> idem
    v1 <-- "prior events only" --> vel
    v2 <-- "v2: namespace" --> vel
    v1 --> decision
    v2 --> decision

    data --> audit --> train --> artifact -. "FRE_MODEL_PATH" .-> v1
    audit --> replay -- "chronological<br/>POST /v2/score" --> api
    api --> metrics --> prom
    stream --> metrics
    api -. "labels joined to<br/>served decisions" .-> feedback
    feedback -- "retrain" --> train
    feedback --> gate
    artifact --> gate
    cd -. "GET /ready until revision<br/>= deployed commit (bounded)" .-> api
```

More detail: [architecture](docs/architecture.md) ·
[leakage controls](docs/leakage-safe-preprocessing.md) ·
[v2 pre-authorisation contract](docs/preauthorisation-v2.md) ·
[replay benchmark](docs/paysim-preauth-replay.md) · [threat model](docs/threat-model.md) ·
[every doc, grouped](#documentation)

### Results summary

| Policy, data | Transactions | Fraud prevalence | Review rate | Precision | Recall | Average precision | Fraud value flagged | Legitimate value flagged | Calibration |
|---|---|---|---|---|---|---|---|---|---|
| v2 rules, fixture replay (A) | 26 | 23.08% (6/26) | 15.38% (4/26) | 0.750 (3/4; 95% CI 0.301–0.954) | 0.500 (3/6; 95% CI 0.188–0.812) | 0.602 | 99.63% (416,025 / 417,580) | 1.14% (3,000 / 263,523.59) | n/a (not a probability) |
| Baseline: amount ≥ 200,000, same fixture (A) | 26 | 23.08% (6/26) | 11.54% (3/26) | 0.667 (2/3; 95% CI 0.208–0.939) | 0.333 (2/6; 95% CI 0.097–0.700) | 0.443 | 99.38% (415,000 / 417,580) | 94.87% (250,000 / 263,523.59) | n/a (not a probability) |
| v1 rules only, synthetic test window (B) | 1600 | 1.125% (18/1600) | 3.1875% (51/1600) | 0.353 (18/51; 95% CI 0.236–0.490) | 1.000 (18/18; 95% CI 0.824–1.000) | 0.447 | 100.00% (7,388,258.86 / 7,388,258.86) | 5.38% (3,774,315.62 / 70,157,775.85) | n/a (not a probability) |
| v1 logistic model, synthetic test window (B) | 1600 | 1.125% (18/1600) | 1.125% (18/1600) | 1.000 (18/18; 95% CI 0.824–1.000) | 1.000 (18/18; 95% CI 0.824–1.000) | 1.000 | 100.00% (7,388,258.86 / 7,388,258.86) | 0.00% (0 / 70,157,775.85) | ECE 0.0004 |

Reproduce: **(A)** `make replay-fixture`, which sends 26 hand-built rows through the real
`/v2/score` app (REVIEW and BLOCK count as flagged) and compares it with
[one fixed amount rule](docs/paysim-preauth-replay.md#baseline-comparison). The value columns weight each
payment by its amount ([value-weighted outcomes](docs/paysim-preauth-replay.md#value-weighted-outcomes)):
v2 catches half the frauds by count but 99.6% of the fraud value, and the baseline's single
false alarm is a 250,000 payment, so it holds up 94.9% of legitimate value. **(B)** `make train-synthetic`, which trains
on generated data and tests on a later window after a 24-step embargo (flagged = score ≥ 0.5);
its value columns and [per-type split](#value-and-per-type-outcomes) come from the same
`value` / `by_transaction_type` contract as the replay. All 18 test frauds are TRANSFER (12) or
CASH_OUT (6); the rules' 33 false alarms are 27 CASH_OUT and 6 TRANSFER.
Precision and recall carry 95% [Wilson score intervals](#confidence-intervals) from the same
counts (`confidence_95` in both reports).

"Review rate" above counts every payment v2 flagged (REVIEW or BLOCK). Split by
[decision tier](docs/paysim-preauth-replay.md#decision-tiers) (`by_decision`, same command A):

| v2 tier, fixture replay (A) | Payments (share) | Fraud in tier | Fraud value | Legitimate value |
|---|---|---|---|---|
| BLOCK (hard decline) | 1 (3.85%; 95% CI 0.7–18.9%) | 1.000 (1/1; 95% CI 0.207–1.000) | 1,025 | 0 |
| REVIEW (analyst queue) | 3 (11.54%; 95% CI 4.0–29.0%) | 0.667 (2/3; 95% CI 0.208–0.939) | 415,000 | 3,000 |
| APPROVE | 22 (84.62%; 95% CI 66.5–93.9%) | 0.136 (3/22; 95% CI 0.047–0.333) | 1,555 | 260,523.59 |

On the fixture the only hard decline is a 1,025 fraud, while both large frauds (415,000
together) go to the review queue: blocking is not where the value is caught here.
[Per rule](docs/paysim-preauth-replay.md#rule-attribution) (`by_rule`, same command A), the
broad type rule P001 fires on 16 payments, 12 of them approved, and the origin-velocity rule
P005 fires once, on a fraud that is still approved (5/6 and 1/6 of the frauds covered).
Split into [3-step time windows](docs/paysim-preauth-replay.md#time-slice-stability)
(`by_time_slice`; the same fixture via `python scripts/replay_paysim_preauth.py --in-process
--slice-steps 3`, with `FRE_REPLAY_HMAC_KEY` set as `make replay-fixture` sets it), the same
policy has precision 1.000 (3/3) and recall 0.750 (3/4) in steps 1–3 but 0.000 (0/1) and
0.000 (0/2) in steps 4–6: the overall 0.750 / 0.500 averages two very different windows
(their intervals still overlap on 10–16 payments).
Every other cut-off on the same scores is listed as an
[operating point](docs/paysim-preauth-replay.md#operating-points) (`operating_points`, same
command A): the 0.50 cut-off reproduces the served result above, and lowering it to 0.25
would catch 4/6 frauds with 7 alerts (precision 0.571, 4/7) but hold up 96.9% of legitimate
value (255,400 / 263,523.59), because the extra alerts include the 250,000 legitimate payment.

**Limitations.** All data here is synthetic, so none of this is evidence of production
performance. The generated data is almost perfectly separable, which is why the model looks
perfect: (B) proves the pipeline runs, not that the model is good. The fixture is built to
hit every code path (including fraud the amount rule cannot see), so v2 beating the baseline
there is by construction, and 26 rows support no performance claim: the intervals show it, since
v2's and the baseline's precision intervals overlap almost entirely. A and B use different data and
must not be ranked against each other. Rule scores are heuristic points, not calibrated
probabilities.

## Overview

The scoring has two layers:

1. **Transparent rules** (R001–R008), points-based, readable by an analyst. These work
   from day one with no training data.
2. **An optional model** trained on [PaySim](docs/dataset-paysim.md): a logistic-regression
   baseline (its per-feature contributions are exact, so the explanation *is* the model) or
   gradient-boosted trees with exact TreeSHAP explanations. Both are served in pure Python.

The offline pipeline shares feature code with the API, uses prior-event velocity and a
time-based split with a gap. These controls address temporal and label leakage, but do
not establish that all inputs are available before authorisation. The current v1 model
and rules consume post-transaction balances (`newbalanceOrig`, `newbalanceDest`). Treat
v1 as a retrospective scoring demonstration, not a live pre-authorisation decision engine.
See [the decision-time contract](docs/decision-time-contract.md) and
[preprocessing controls](docs/leakage-safe-preprocessing.md).

> **Status:** engineering demonstration, not a production payment-authorisation service. The v1
> model is retrospective; v2 is a separate rules-only pre-authorisation baseline. PaySim is
> synthetic and has known artefacts, so offline metrics do not establish live fraud efficacy.

---

## Contents

- [Start here](#start-here)
- [Overview](#overview)
- [Quick start](#quick-start)
- [API](#api)
- [How scoring works](#how-scoring-works)
- [Training on PaySim](#training-on-paysim)
- [Streaming mode](#streaming-mode-kafka-skeleton)
- [Architecture](#architecture)
- [Documentation](#documentation)
- [Testing](#testing)
- [Docker](#docker)
- [CI/CD and branches](#cicd-and-branches)
- [Configuration](#configuration)
- [Project layout](#project-layout)
- [Roadmap](#roadmap)

---

## Quick start

```bash
git clone https://github.com/Csaf111/realtime-fraud-risk-engine.git
cd realtime-fraud-risk-engine
python -m venv .venv && source .venv/bin/activate
make install          # pip install -e ".[dev]"
make test             # full suite, coverage gate 85%
make run              # http://localhost:8000/docs
```

In another terminal:

```bash
curl -s localhost:8000/v1/score -H 'content-type: application/json' \
  -d @scripts/sample_fraud.json | python -m json.tool
```

Try the separate pre-authorisation contract:

```bash
curl -s localhost:8000/v2/score -H 'content-type: application/json' \
  -d @scripts/sample_preauth.json | python -m json.tool
```

Or with Docker: `docker compose up --build`.

Setting up on a new machine (macOS, Linux or Windows/WSL, from installing Python or Docker
through training a model and smoke-testing it)? Follow [docs/local-setup.md](docs/local-setup.md).

## API

Interactive docs live at `/docs` (Swagger) and `/redoc`.

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/score` | Score one transaction |
| `POST` | `/v1/score/batch` | Score up to `FRE_MAX_BATCH_SIZE` transactions **in order** |
| `POST` | `/v1/labels` | Report delayed fraud labels for scored transactions (monitoring only) |
| `GET` | `/v1/rules` | The retrospective v1 rulebook |
| `POST` | `/v2/score` | Pre-authorisation rules-only scoring under a separate request contract |
| `GET` | `/v2/rules` | The pre-authorisation rulebook (P001–P006) |
| `GET` | `/health` | Liveness |
| `GET` | `/ready` | Readiness + mode (`rules-only` / `rules+model`) + model version + running `revision` (Git SHA from `FRE_REVISION`, `null` if unset); pings Redis backends (including the `redis.asyncio` clients in `async` mode, each bounded by `FRE_READY_TIMEOUT_S`) and returns `503` if one is unreachable |
| `GET` | `/metrics` | Prometheus-format counters, latency histogram, per-rule hits, score histogram |

The separate [pre-authorisation v2 contract](docs/preauthorisation-v2.md) accepts only initiation-time facts and prior velocity; it rejects post-event balances and labels. It is rules-only, uses isolated velocity/idempotency namespaces, and is not a calibrated fraud probability. A non-empty transaction ID and an enabled idempotency backend are required; if idempotency is disabled, v2 returns `503`.

Every response carries an `x-request-id` header. The API echoes yours or generates one.

**API-key authentication (optional).** Set `FRE_API_KEYS` (comma-separated, so keys can be
rotated with an overlap) and every `/v1/*` and `/v2/*` path requires `Authorization: Bearer <key>` or
`x-api-key: <key>`; unknown `/v1` and `/v2` paths are denied too. `POST /v1/labels` has its own scope:
set `FRE_LABEL_API_KEYS` so a payment client that can score cannot also post fraud labels
(which would poison the `fre_label_*` metrics and the retraining feedback log); unset, it
falls back to `FRE_API_KEYS`. The check runs in an ASGI middleware **before** the body is
read, so an unauthenticated caller gets `401` + `WWW-Authenticate` without costing any
parsing or seeing a `422` schema error. Keys must be 16-256 printable ASCII characters, are
held only as SHA-256 digests, compared in constant time, and never logged or exported
(failures: `fre_auth_failures_total{scope, reason}`). `/health`, `/ready`, `/metrics` and
the docs stay open for probes and scrapers. With no keys set the API is open, as before, and
a `staging` / `production` replica logs a warning for every open scope.

```bash
export FRE_API_KEYS="$(openssl rand -hex 24)"
curl -s -X POST localhost:8000/v1/score -H "x-api-key: $FRE_API_KEYS" \
  -H 'content-type: application/json' -d @scripts/sample_benign.json
```

`/health` is liveness only (the process is up). `/ready` is the probe to route traffic on:
when `FRE_VELOCITY_BACKEND=redis` or `FRE_IDEMPOTENCY_BACKEND=redis`, it pings each Redis
backend on every call, reports `"dependencies": {"velocity_store": "ok", ...}`, and answers
`503` with `"status": "not_ready"` while any of them is unreachable, so a load balancer stops
sending a replica requests it would fail. With `FRE_SCORE_EXECUTION=async` the `redis.asyncio`
clients that actually serve scoring are probed too (`async_velocity_store`,
`async_idempotency_store`): they have their own connection pools, so the blocking clients being
healthy proves nothing about them. Pings run concurrently and each is cut off after
`FRE_READY_TIMEOUT_S` (default `2`), so a hung Redis reports `error: TimeoutError` instead of
hanging the probe past the load balancer's own timeout. It recovers on its own once Redis is back. Failures
are reported as `error: <ExceptionType>` only; the full error (which may include the Redis
host) goes to the log, never to the response.

Request bodies are capped at `FRE_MAX_BODY_BYTES` (2 MiB by default) **before** any JSON is
parsed, so an oversized payload is refused with `413` without being buffered or decoded,
including chunked uploads without a `Content-Length`.

Scoring is **idempotent per `transaction_id`**. Retrying a request with the same id and the
same payload returns the original result (with an `x-idempotent-replay: true` header) and
does not record the transaction in velocity state again, so a client or gateway retry can't
inflate its own account's velocity or get a harsher decision the second time. The same id
with a *different* payload is rejected with `409`; a duplicate that arrives while the first
is still being scored waits for it (or gets `503` + `Retry-After` after 5 s). The batch
endpoint applies the same rule to every transaction it records, rejects a batch that
reuses one id for different payloads before scoring any of it, and what-if batches
(`update_state: false`) bypass the cache. The last `FRE_IDEMPOTENCY_CAPACITY` ids are kept
per replica; requests without a `transaction_id` are always scored.

With several replicas behind a load balancer, a retry often lands on a *different* replica.
Set `FRE_IDEMPOTENCY_BACKEND=redis` (same `redis` extra and `FRE_REDIS_URL` as the velocity
backend) to share claims and results across replicas: exactly one request cluster-wide wins
`SET NX` on `<FRE_IDEMPOTENCY_KEY_PREFIX>:<transaction_id>` and scores the id, every other
replica replays its result (or gets `409` / waits, as above). A claim is a 30 s lease, so a
replica that dies mid-request can't wedge an id; completing or releasing is compare-and-set
on the claim token, so a stale claimant never overwrites a newer one
(`fre_idempotency_lease_lost_total`). Results are kept for `FRE_IDEMPOTENCY_TTL_SECONDS`
(default 24 h) instead of the capacity bound.

### Monitoring metrics

`/metrics` exports, alongside request/decision counts and scoring latency:

| Metric | Type | Use |
|---|---|---|
| `fre_scored_total` | counter | Transactions scored (denominator for hit rates) |
| `fre_rule_hits_total{rule="R00x"}` | counter | Times each rule fired |
| `fre_risk_score` | histogram (0.1 … 1.0) | Distribution of final risk scores |
| `fre_score_psi` | gauge | PSI of the last `FRE_DRIFT_WINDOW` scores vs the training score reference (only with `FRE_SCORE_REFERENCE_PATH`, once `FRE_DRIFT_MIN_SAMPLES` scores are in) |
| `fre_score_drift_window_count` | gauge | Live scores currently in the drift window |
| `fre_feature_psi{feature}` | gauge | PSI of each model input over the last `FRE_DRIFT_WINDOW` transactions vs the training feature reference (only with `FRE_FEATURE_REFERENCE_PATH`, once warm) |
| `fre_feature_drift_window_count` | gauge | Feature vectors currently in the feature drift window |
| `fre_velocity_keys` | gauge | Account keys held by the in-memory velocity store (bounded by accounts active in the last `FRE_VELOCITY_WINDOW_STEPS`) |
| `fre_velocity_evicted_keys_total` | counter | Idle velocity keys evicted once all their events left the window (in-memory backend only) |
| `fre_idempotent_replays_total` | counter | Retried `transaction_id`s answered from the idempotency cache (not re-scored or re-observed) |
| `fre_idempotency_conflicts_total` | counter | `transaction_id`s reused with a different payload (`409`) |
| `fre_idempotency_keys`, `fre_idempotency_evicted_total` | gauge / counter | Ids held for replay; oldest ids evicted at `FRE_IDEMPOTENCY_CAPACITY` (in-memory backend only) |
| `fre_idempotency_lease_lost_total` | counter | Redis backend: claims whose lease expired and was taken over before the result was stored |
| `fre_feature_drift_skipped_total` | counter | Feature vectors skipped because a value was non-finite |
| `fre_shadow_scored_total`, `fre_shadow_errors_total` | counter | Shadow model successes / failures (only with `FRE_SHADOW_MODEL_PATH`) |
| `fre_shadow_decisions_total{decision}` | counter | Decisions the shadow model *would* have made |
| `fre_shadow_disagreements_total{primary,shadow}` | counter | Live vs shadow decision mismatches |
| `fre_shadow_abs_score_delta_sum`, `fre_shadow_latency_ms_sum` | counter | Score gap and extra latency, for averages |
| `fre_http_responses_total{route,status}` | counter | Every HTTP response by route template and status code, including `401` / `413` / `422` rejected before a handler runs; unknown paths share `route="unmatched"` |
| `fre_http_request_duration_ms{route}` | histogram (1 … 1000 ms) | End-to-end request duration per route template (middleware + parsing + scoring), vs `fre_scoring_latency_ms` which times the engine only |
| `fre_labels_received_total{status}` | counter | Delayed labels by join result: `matched`, `unknown`, `duplicate` |
| `fre_labelled_outcomes_total{decision,label}` | counter | Served decisions joined to their label (`fraud` / `legit`) |
| `fre_label_precision{level}`, `fre_label_recall{level}` | gauge | Rolling precision / recall over the last `FRE_LABEL_WINDOW` labelled outcomes; `level="alert"` (REVIEW or BLOCK) and `level="block"` |
| `fre_label_pending`, `fre_label_pending_evicted_total`, `fre_label_window_count` | gauge / counter | Decisions awaiting a label, those dropped unlabelled, labelled outcomes in the window |

Per-rule hit rate in PromQL:
`rate(fre_rule_hits_total[1h]) / ignoring(rule) group_left rate(fre_scored_total[1h])`.
A jump in one rule's hit rate, or a shift in the score histogram, is the earliest signal of
upstream data changes or a new attack pattern. Labels carry only rule codes, never account
names or amounts.

Server error ratio and rejection mix in PromQL (`fre_requests_total` is counted inside
the handlers, so it misses every request rejected before one runs; the `fre_http_*` series
see them all):

```yaml
- alert: FraudApiServerErrors
  expr: |
    sum(rate(fre_http_responses_total{route=~"/v1/.*",status=~"5.."}[5m]))
      / sum(rate(fre_http_responses_total{route=~"/v1/.*"}[5m])) > 0.01
  for: 10m
  labels: {severity: page}
  annotations:
    summary: "More than 1% of scoring API responses are 5xx"
```

`sum by (status) (rate(fre_http_responses_total{route="/v1/score"}[15m]))` shows whether
rejections are auth (`401`), oversize (`413`), schema (`422`) or idempotency conflicts (`409`).

Shadow disagreement rate in PromQL:
`sum(rate(fre_shadow_disagreements_total[1h])) / rate(fre_shadow_scored_total[1h])`.
Watch the `primary="APPROVE",shadow="BLOCK"` cell before promoting a candidate model.

### Score drift (PSI)

Training writes `models/baseline.score_reference.json`: the share of served scores in each
histogram bin on the most recent `--validation-frac` of the training window, computed with
`--model-weight` (label-free, never the test window). Serve it alongside the model:

```bash
FRE_MODEL_PATH=models/baseline.json \
FRE_SCORE_REFERENCE_PATH=models/baseline.score_reference.json make run
```

`fre_score_psi` then compares a rolling window of live scores with that reference
(PSI < 0.1 stable, 0.1–0.25 moderate, > 0.25 significant). A Prometheus alert:

```yaml
- alert: FraudScoreDrift
  expr: max(fre_score_psi) > 0.25
  for: 30m
  labels: {severity: warning}
  annotations:
    summary: "Live fraud score distribution has drifted from the training window"
```

The window is per replica. Use the reference built with the same `FRE_MODEL_WEIGHT` you
serve, and retrain the reference whenever the model changes; a bad reference file stops
the API at startup rather than reporting nonsense.

### Feature drift (PSI per input)

Score PSI tells you *that* the distribution moved; feature PSI tells you *which input*
moved. Training also writes `models/baseline.feature_reference.json`: decile cut points
and bin shares for every feature in `FEATURE_NAMES`, from the same train-window tail
(label-free, point-in-time features, never the test window). Binary features collapse to
two or three bins; live values beyond the training range land in the last bin.

```bash
FRE_MODEL_PATH=models/baseline.json \
FRE_SCORE_REFERENCE_PATH=models/baseline.score_reference.json \
FRE_FEATURE_REFERENCE_PATH=models/baseline.feature_reference.json make run
```

`fre_feature_psi{feature="log_amount"}` (one series per model input, fixed label set)
uses the same window and warm-up as score PSI. Investigate the top movers when the score
alert fires:

```yaml
- alert: FraudFeatureDrift
  expr: max by (feature) (fre_feature_psi) > 0.25
  for: 1h
  labels: {severity: info}
  annotations:
    summary: "Model input {{ $labels.feature }} has drifted from the training window"
```

Feature references work in rules-only mode too (the features are computed either way).
A reference whose feature set differs from the serving code stops the API at startup.

### Delayed-label performance monitoring

Drift says the inputs moved; labels say whether the engine still catches fraud. Chargebacks
and analyst verdicts arrive late, so post them back by `transaction_id` whenever they land:

```bash
curl -s localhost:8000/v1/labels -H 'content-type: application/json' \
  -d '{"labels": [{"transaction_id": "demo-fraud-001", "is_fraud": true}]}'
# {"matched": 1, "unknown": 0, "duplicate": 0}
```

Each replica keeps up to `FRE_LABEL_PENDING_CAPACITY` served decisions (score and decision
only, no transaction data) for transactions that carried a `transaction_id`. A label joins
to that decision, and `fre_label_precision` / `fre_label_recall` report rolling performance
over the last `FRE_LABEL_WINDOW` labelled outcomes. What-if batch scores
(`update_state=false`) are not tracked; labels for unknown or evicted ids count as
`unknown`, retries as `duplicate`, and neither is double-counted. Precision and recall are
omitted until defined. A recall alert:

```yaml
- alert: FraudRecallDrop
  expr: min(fre_label_recall{level="alert"}) < 0.5 and min(fre_label_window_count) > 200
  for: 6h
  labels: {severity: warning}
  annotations:
    summary: "Labelled recall of REVIEW+BLOCK has dropped"
```

Labels are used **only** for these metrics (and the optional feedback log below): they never reach features, rules, the model or
the velocity store, so posting one cannot change a later score (tested). State is per
replica: send labels to the replica that scored the transaction, or sum
`fre_labelled_outcomes_total` across replicas in Prometheus to compute cluster-wide rates.

#### Feedback log for retraining

Set `FRE_FEEDBACK_LOG_PATH` and every label that joins a served decision also appends one
JSON line holding the **served** point-in-time feature vector, the label and metadata:

```json
{"schema":1,"transaction_id":"demo-fraud-001","step":7,"model_version":"rules-v0.1.0+...",
 "risk_score":0.91,"decision":"BLOCK","is_fraud":true,"features":{"log_amount":12.43,...}}
```

Because the features are the exact values the engine scored with (frozen before the label
existed), a retrain on this log has online/offline parity by construction.
`fraud_engine.feedback.read_feedback` validates each line (schema version, feature set equal
to `FEATURE_NAMES`, finite values) and `feedback_dataset` returns time-ordered, id-deduped
`(X, y, steps)`; ids, `step`, score and decision are metadata and never enter `X`. Writes
are best-effort: failures increment `fre_feedback_write_errors_total` and never fail
`/v1/labels`; successes count in `fre_feedback_records_total`. Without the setting, no
features are retained in memory. With several replicas, give each its own file and
concatenate (`feedback_dataset` dedupes by id).

#### Retraining from the feedback log

```bash
# Concatenate replica logs, retrain a candidate on the served vectors, write a feature reference
python -m fraud_engine.train --feedback data/feedback.jsonl --out models/candidate.json --model gbt
# Deploy it next to the live model; compare via fre_shadow_* before any promotion
FRE_SHADOW_MODEL_PATH=models/candidate.json uvicorn fraud_engine.api:app
```

`--feedback` reuses the PaySim pipeline's temporal split, embargo gap (`--gap-steps`) and
`leakage_checks`, so the candidate is evaluated on later, unseen labelled traffic. Its
metrics report the candidate (`model`) next to the live engine's own logged scores on the
same test window (`served_baseline`): the bar a candidate must clear. The logged score is a
baseline only and never a feature. The log holds no raw transactions, so rules cannot be
re-run: `--review-budget`/`--block-budget` and `--rules-floor` are rejected and no blended
score reference is written (the per-feature drift reference is). Labelled traffic is a
selected sample (mostly what was reviewed or charged back), so treat the test metrics as
optimistic and let shadow agreement decide promotion.

#### Promotion gate

Shadow metrics show how often a candidate disagrees with live, not which one is right. Once
more labels have arrived, replay the feedback log through both artifacts and gate on it:

```bash
python -m fraud_engine.promote --live models/baseline.json --candidate models/candidate.json \
    --feedback data/feedback.jsonl --max-pr-auc-drop 0 --max-recall-drop 0 \
    --report reports/promotion.json   # exit 0 = PASS, 1 = FAIL or too little evidence, 2 = could not run
```

Both models score the served feature vectors (no labels, ids, `step` or logged scores), and
the report gives live vs candidate PR-AUC/ROC-AUC/precision/recall, the deltas, decision
agreement and fraud newly caught/missed. The evaluation window starts after the training
window + embargo of any model trained with `--feedback` (read from its metadata); an
`--after-step` inside it is a `LeakageError`. A window with fewer than `--min-positives`
labelled frauds (or no legitimate rows) is refused, never passed.

The exit code is the verdict, so a pipeline can tell "do not promote" from "the gate never
ran": `1` is only ever FAIL or BLOCKED (too little evidence), while a missing, unreadable,
malformed or digest-mismatched artifact, a missing or corrupt feedback log, a
feedback-trained artifact without a recorded split, or a window overlapping training data
exits `2` with one `error:` line and no traceback. Pin the reviewed artifacts with
`--live-sha256` / `--candidate-sha256` (same digests as `FRE_MODEL_SHA256`); the report's
`artifacts` block names both by the SHA-256 of the exact bytes that were scored.

### Request

Field names match the PaySim columns, so a dataset row can be posted as-is once you remove
the labels. Sending `isFraud` or `isFlaggedFraud` returns **422**.

```json
{
  "transaction_id": "demo-fraud-001",
  "step": 1,
  "type": "TRANSFER",
  "amount": 250000.0,
  "nameOrig": "C1305486145",
  "oldbalanceOrg": 250000.0,
  "newbalanceOrig": 0.0,
  "nameDest": "C553264065",
  "oldbalanceDest": 0.0,
  "newbalanceDest": 0.0
}
```

### Response

```json
{
  "transaction_id": "demo-fraud-001",
  "risk_score": 0.8,
  "decision": "BLOCK",
  "rules_score": 0.8,
  "model_score": null,
  "reasons": [
    "R002: Origin account emptied by this transaction",
    "R005: Destination balance unchanged after inbound funds",
    "R001: High-risk transaction type (TRANSFER / CASH_OUT)",
    "R003: Amount at or above high-value threshold"
  ],
  "rule_hits": [{"code": "R002", "description": "Origin account emptied by this transaction", "points": 30.0}, "..."],
  "top_features": [],
  "model_version": "rules-v0.1.0",
  "latency_ms": 0.12
}
```

With a model loaded, `model_score` is filled in and `top_features` lists the features that
pushed risk up, each with its exact log-odds contribution. With `FRE_EXPLAIN_MODE=flagged`,
`top_features` (and the `MODEL:` reasons) are only computed for `REVIEW` / `BLOCK`
decisions; an `APPROVE` returns the same score and decision with `top_features: []`.

## How scoring works

```
features   = compute_features(txn, velocity_snapshot_before_txn)
rules      = Σ points of fired rules, capped at 100  → rules_score ∈ [0, 1]
model      = σ(intercept + Σ coef_i · (x_i − μ_i) / σ_i)      (optional, logistic)
           | σ(base + Σ_trees tree(x))                         (optional, --model gbt)
risk_score = max(w · model + (1 − w) · rules, f · rules)     (w = FRE_MODEL_WEIGHT,
                                                              f = FRE_RULES_FLOOR, default 0)
decision   = BLOCK if ≥ block_threshold, REVIEW if ≥ review_threshold, else APPROVE
```

### Rules

| Code | Fires when | Points |
|---|---|---|
| R001 | Type is `TRANSFER` or `CASH_OUT` (the only fraud types in PaySim) | 15 |
| R002 | Origin is emptied (≥95% of balance, new balance 0) by TRANSFER/CASH_OUT | 30 |
| R003 | Amount ≥ `FRE_HIGH_AMOUNT_THRESHOLD` (default 200,000) | 15 |
| R004 | Origin balances don't reconcile with the amount | 10 |
| R005 | Customer destination balance unchanged after inbound funds | 20 |
| R006 | Amount exceeds the origin's available balance | 10 |
| R007 | Destination received ≥5 payments in the velocity window (mule signal) | 15 |
| R008 | Origin sent ≥3 payments in the velocity window | 10 |

### Features (17)

`log_amount`, one-hot `type_*` (CASH_IN baseline), signed-log `orig_balance_error` and
`dest_balance_error`, `orig_drained`, `amount_to_orig_balance` (capped), `dest_is_merchant`,
`dest_zero_balances`, cyclic `hour_sin` / `hour_cos`, and velocity features
(`orig_txn_count_window`, `log_orig_amount_window`, `dest_inbound_count_window`,
`log_dest_inbound_window`).

Velocity is computed from a `VelocityStore` that is read **before** the current event and
updated **after** it, so a transaction never sees itself or the future.

### Shared velocity state (multi-replica)

By default the store is in-process, so each replica only sees its own traffic. Set
`FRE_VELOCITY_BACKEND=redis` to keep velocity in Redis sorted sets keyed by account
(`<prefix>:orig:<nameOrig>` / `<prefix>:dest:<nameDest>`, score = step), shared by every
replica:

```bash
pip install -e ".[redis]"          # redis-py is optional; the default image stays slim
FRE_VELOCITY_BACKEND=redis FRE_REDIS_URL=redis://localhost:6379/0 make run
```

`RedisVelocityStore` implements the same `VelocityBackend` interface and window semantics
as the in-memory store; a parity test replays a random step-ordered stream through both
and requires identical snapshots. Serving reads and writes velocity in one atomic
`snapshot_and_record` step: a single lock in memory; in Redis, by default one server-side
Lua script call (`EVALSHA`) that reads the window, increments the sequence and writes the
event without any other command interleaving, so each event costs one round trip and never
retries, however hot the account. `FRE_REDIS_VELOCITY_ATOMIC=watch` selects the previous
optimistic `WATCH`/`MULTI` transaction instead (for servers with scripting disabled;
retried on conflict, `VelocityContentionError` after `max_atomic_retries`). Both modes write
identical members, so replicas on different modes can share keys during a rolling deploy;
the orig, dest and sequence keys must live on one Redis node (no cross-slot Cluster). A burst of concurrent transactions on the *same account*, even
across replicas, is therefore serialised: the k-th event sees the k-1 before it instead of
all of them reading the same stale count and slipping under the velocity rules. Events in
the same step still have no defined order between them; partition traffic by account if
you need a strict order.

## Training on PaySim

1. Get the data (details and licence in [docs/dataset-paysim.md](docs/dataset-paysim.md)):
   ```bash
   kaggle datasets download -d ealaxi/paysim1 -p data/raw --unzip
   mv data/raw/PS_*.csv data/raw/paysim.csv
   ```
2. Audit it and pin it ([data-quality gate](docs/paysim-data-quality-gate.md)). The first run
   prints `dataset.sha256` / `dataset.size_bytes`; record them, and later runs (yours or a
   reviewer's) fail with exit status 2 if their copy is a different file:
   ```bash
   make audit-paysim                                    # schema + row checks, prints the digest
   make audit-paysim PAYSIM_SHA256=<hex> PAYSIM_SIZE=<bytes>   # also verify the pin
   ```
3. Train:
   ```bash
   make train
   # or a quicker run on the first 500k rows:
   python -m fraud_engine.train --data data/raw/paysim.csv --nrows 500000
   ```
4. Serve it:
   ```bash
   FRE_MODEL_PATH=models/baseline.json make run
   ```

`train.py` always prints **model vs rules-only** metrics (ROC-AUC, PR-AUC, precision,
recall) on a future, gapped test window, with the counts behind each rate (transactions,
flagged, confusion matrix). A metric whose denominator is zero is `null`, never `0`: a model
that flags nothing has undefined precision, not 0% precision. It also writes `models/baseline.metrics.json`
with the split boundaries and the leakage report.

### Value and per-type outcomes

Counts alone hide what a fraud team pays for: one missed 2M transfer outweighs fifty caught
small payments. For both the model and the rules-only baseline, the training metrics JSON
also carries the same two blocks the [replay report](docs/paysim-preauth-replay.md#value-weighted-outcomes) has:

- `value`: fraud value flagged and missed (`value_recall`) and legitimate value held up
  (`legitimate_value_flag_rate`), exact decimal sums with payment counts beside them;
- `by_transaction_type`: every metric above (counts, rates, Wilson intervals, ROC-AUC,
  PR-AUC, `value`) inside each transaction type, sorted by type name. A type with no fraud
  (PaySim's CASH_IN, PAYMENT, DEBIT) has `recall`, `pr_auc` and `value_recall` `null`, not 0.

The raw `amount` and `type` reach the evaluator as evaluation-only columns of the feature
frame (`EVAL_COLUMNS`), read after scoring. The model still sees them only through
`log_amount` and the `type_*` indicators, and `leakage_checks` refuses either raw column as
a feature. `train --feedback` and the promotion gate have no raw transaction, so their
reports keep the count-only shape.

### Confidence intervals

A precision of 1.000 from 18 alerts and one from 18,000 are different findings. Every report
built on the shared evaluation contract (training metrics for model and rules-only, the
replay report overall and per transaction type, and its amount baseline) carries
`confidence_95`: a 95% [Wilson score interval](https://en.wikipedia.org/wiki/Binomial_proportion_confidence_interval#Wilson_score_interval)
`[lower, upper]` for prevalence, review rate, precision and recall, worked out from the
same counts as the rate.

```json
"precision": 0.75,
"confidence_95": {"method": "wilson", "precision": [0.300642, 0.954413], ...}
```

Wilson rather than the textbook normal interval because fraud rates sit at the edges: at
18/18 the normal interval is exactly `[1, 1]`, while Wilson says `[0.824, 1]`. An interval
is `null` exactly when its rate is (nothing flagged, no fraud). Each treats its denominator
as fixed and rows as independent, which payments from one account are not, so it is a floor
on the uncertainty, not a guarantee (`fraud_engine.evaluation.wilson_interval`).

### Probability calibration (Brier, reliability bins)

Ranking metrics don't say whether a score of 0.7 means "70% fraud". Both models are fit
with class-balanced weights, which inflates probabilities for the rare class, so training
also reports calibration of the model's probabilities on the same test window
(`calibration` in the metrics JSON, plus a one-line summary on stdout). On the synthetic
CI data, which is nearly separable, it looks like this; expect far larger gaps on PaySim:

```
Calibration (test window): Brier=0.0000 skill=1.000 ECE=0.0004 mean score=0.0116 vs fraud rate=0.0112
```

- `brier`, with `brier_reference` (always predicting the window's fraud rate) and
  `brier_skill = 1 - brier / brier_reference` (`null` for a single-class window);
- `ece` / `mce`: count-weighted mean and maximum gap between mean score and observed fraud
  rate over 10 equal-width score bins, with the full reliability table in `bins`.

It is evaluation only (labels of the test window, read after fitting; no recalibration map
is fitted or served). The rules score and the served blend are heuristic points, not
probabilities, so they get no calibration report. `train --feedback` reports the
candidate's calibration the same way. A large ECE is a reason to set thresholds from an
alert budget (below) rather than reading `risk_score` as a probability.

### Pinning the model artifact (SHA-256)

Training prints the artifact's digest (`Pin it: FRE_MODEL_SHA256=…`; `train --feedback`
prints `FRE_SHADOW_MODEL_SHA256=…`). Deploy it next to the path:

```bash
FRE_MODEL_PATH=models/baseline.json \
FRE_MODEL_SHA256=$(sha256sum models/baseline.json | cut -d' ' -f1) make run
```

The engine hashes the exact bytes it is about to parse (read once, so there is no
check-then-reopen race) and refuses to start with `ArtifactIntegrityError` on a mismatch,
so a swapped, truncated or stale file on a volume never scores traffic. A failed start
keeps the replica out of rotation (readiness never goes green). `/ready` reports
`model_sha256` (always, when a file was loaded) and `model_pinned`, plus
`shadow_model_sha256` for a shadow candidate, so you can confirm every replica serves
the same bytes. Digests are case-insensitive and may carry a `sha256:` prefix. Setting a
pin without its path is a configuration error.

### Thresholds from an alert budget

Ops teams size queues in capacity, not probabilities. Pass the share of traffic you can
afford to review and to block, and training recommends matching thresholds:

```bash
python -m fraud_engine.train --data data/raw/paysim.csv \
    --review-budget 0.01 --block-budget 0.002   # review ≤ 1%, block ≤ 0.2%
# ...
# Recommended: FRE_REVIEW_THRESHOLD=0.41 FRE_BLOCK_THRESHOLD=0.87 FRE_MODEL_WEIGHT=0.6
```

Thresholds are picked on the most recent `--validation-frac` (default 20%) of the
training window using only the served score distribution (no labels), then evaluated on
the held-out test window: `alert_budget.test` in the metrics JSON reports the realised
alert count, alert rate, precision and recall at each level. Scores are computed with the same
`blend_risk` the API uses, so set `--model-weight` to your `FRE_MODEL_WEIGHT` (and
`--rules-floor` to your `FRE_RULES_FLOOR`).

### Rules as a hard score floor

A blended model can be confidently wrong: with `FRE_MODEL_WEIGHT=0.8`, a model that
outputs p≈0 pulls a transaction that drains an account through a mule (rules score 0.9)
down to 0.18 and approves it. `FRE_RULES_FLOOR=f` (0-1) makes the transparent rules a hard
floor under the blend: `risk_score ≥ f · rules_score`. With `f=1` the model can only ever
*raise* risk above what the rules alone would score. When the floor sets the score, the
response carries a `FLOOR:` reason so analysts can see the model was overruled. The floor
reads nothing but the point-in-time rules score, so it adds no leakage path; training
(`--rules-floor`) applies the identical `blend_risk` for threshold selection and the drift
score reference, and the shadow model is floored the same way. Default `0` keeps the plain
blend.

### Gradient-boosted trees (TreeSHAP)

```bash
python -m fraud_engine.train --data data/raw/paysim.csv --model gbt \
    --n-estimators 100 --max-depth 3 --learning-rate 0.1 --out models/gbt.json
FRE_MODEL_PATH=models/gbt.json make run
```

`--model gbt` fits scikit-learn's `GradientBoostingClassifier` (class-balanced sample
weights) on **exactly the same point-in-time features, split and leakage checks** as the
baseline, then exports every tree to a JSON artifact (`model_type:
"gradient_boosted_trees"`). Training fails if the pure-Python export disagrees with
scikit-learn's log-odds on the test window. The API needs no new dependencies:

- `FRE_MODEL_PATH` / `FRE_SHADOW_MODEL_PATH` load either artifact type automatically, so a
  GBT candidate can be **shadowed** against a live logistic model before promotion.
- `top_features` are exact path-dependent **TreeSHAP** values in log-odds. They are
  additive: `Σ contributions = log_odds(x) − expected_log_odds`, where the expectation is
  the cover-weighted training average.
- `model_version` reads `rules-v…+gbt-<version>` (logistic: `+lr-<version>`).
- Cost is O(trees × leaves × depth²) per request: about 4 ms for 100 depth-3 trees on a
  laptop, so keep ensembles small or raise latency budgets accordingly. Almost all of that
  is TreeSHAP (prediction alone is ~0.02 ms), so `FRE_EXPLAIN_MODE=flagged` skips it for
  approvals: same scores and decisions, explanations only where an analyst will read them.

Artifacts are validated on load (finite values, child indices that can only point
forward, child covers summing to the parent's, depth ≤ 32) — see
[docs/model-artifact-integrity.md](docs/model-artifact-integrity.md).

To try the pipeline without the real dataset: `make train-synthetic` (the metrics are
meaningless, it only proves the plumbing works).

## Streaming mode (Kafka skeleton)

Score an ordered stream instead of HTTP calls, with the same schema checks and engine:

```bash
python -m fraud_engine.stream --input txns.jsonl --output results.jsonl --dead-letter dlq.jsonl
```

Bad messages (invalid JSON, label columns, oversized) go to a dead-letter sink instead of
stopping the consumer, late events can be rejected with `--allowed-lateness`, and a Kafka
loop (`--kafka-topic`, optional `confluent-kafka` client) commits offsets only after each
result is written. Results and dead letters can go back to Kafka with `--output-topic` /
`--dead-letter-topic` (keyed by `transaction_id`, idempotent producer, delivery confirmed
before the input offset is committed). `--metrics-file` exports `fre_stream_*` counters
(received, scored, dead letters by reason, late, commits, decisions, rule hits, watermark) as
a Prometheus textfile. Consumer-group rebalances are handled by `RebalanceListener` (flush on
revoke, watermark reset on assign, `fre_stream_rebalances_total`). Details and ordering caveats: [docs/streaming.md](docs/streaming.md).

## Architecture

The component diagram is at the top, in [Start here](#start-here). Request sequences, the
training pipeline, scoring, CI/CD and scaling notes are in
[docs/architecture.md](docs/architecture.md).

## Documentation

Every page in [`docs/`](docs/), grouped by the question it answers. A test fails if a new
page is not listed here.

**Design and contracts**

- [Architecture](docs/architecture.md): components, request sequences, training pipeline, scaling notes
- [ADR-001: separate pre-authorisation feature contract](docs/adr-001-preauthorisation-contract.md): why v2 exists and what it must not read
- [Decision-time contract](docs/decision-time-contract.md): which inputs exist before authorisation, field by field
- [Pre-authorisation v2](docs/preauthorisation-v2.md): `POST /v2/score` request, rulebook and error contract
- [Contract audit](docs/preauth-contract-audit.md): the CI gate that fails if `/v2` code names a post-event field or label
- [Request correlation](docs/request-correlation.md): how the untrusted `x-request-id` header is bounded
- [Streaming consumer](docs/streaming.md): Kafka mode, at-least-once delivery, redelivery and rebalances

**Data and leakage**

- [PaySim dataset](docs/dataset-paysim.md): source, licence, schema and known artefacts
- [Data-quality gate](docs/paysim-data-quality-gate.md): schema / row checks, the field grammar shared with the replay, and the SHA-256 pin
- [Leakage-safe preprocessing](docs/leakage-safe-preprocessing.md): every leakage path and the control for it

**Evaluation**

- [Replay benchmark](docs/paysim-preauth-replay.md): v2 against a fixed amount baseline, value-weighted outcomes, run manifest
- [Alert-budget evaluation](docs/alert-budget-evaluation.md): precision and recall at a fixed review capacity
- [Partition-aware alert budgets](docs/holdout-alert-metrics.md): the same, per train / validation / test partition
- [Tie-aware average precision](docs/average-precision.md): how AP is computed when scores tie
- [Temporal holdout protocol](docs/temporal-holdout-protocol.md): point-in-time split planner with embargo
- [Temporal holdout CLI](docs/holdout-cli.md): score a supplied holdout reproducibly from the command line
- [Temporal evaluation windows](docs/temporal-evaluation-windows.md): purged chronological windows for later experiments
- [Latency benchmark](docs/performance-benchmark.md): bounded local HTTP load probe

**Operations and risk**

- [Local setup](docs/local-setup.md): from a bare machine to a scoring API on macOS, Linux or Windows
- [CI/CD](docs/cicd.md): branches, gates, deploy semantics and revision verification
- [Model artifact integrity](docs/model-artifact-integrity.md): what the SHA-256 pin does and does not protect
- [Threat model](docs/threat-model.md): assets, trust boundaries, abuse cases and controls
- [Operational risk register](docs/operational-risk-register.md): input integrity, known limitations and release gates
- [Incident response](docs/incident-response.md): severity, triage, rollback and evidence

## Testing

```bash
make test        # everything + coverage (gate: 85%)
make test-fast   # skip the slow end-to-end training tests
make lint typecheck
make audit-contract   # nothing behind /v2 may name a post-event field or label
```

| File | Covers |
|---|---|
| `test_features.py` | Every feature, ordering contract, edge cases |
| `test_state.py` | Window maths, no self/future visibility, caps |
| `test_state_redis.py` | Redis backend (fakeredis): same window semantics, parity with in-memory, shared state across replicas, namespacing |
| `test_state_redis_async.py` | Async Redis velocity client (`redis.asyncio`, fakeredis): byte-identical keys and snapshots vs the sync client (Lua and `WATCH`), interleaved sync/async writers sharing state, atomic concurrent bursts, `WATCH` retries/give-up, engine async path == sync path, `FRE_SCORE_EXECUTION=async` API (replay, `409`, in-flight duplicate claimed off the loop, claim released on failure, fail-fast without Redis) |
| `test_score_execution.py` | `FRE_SCORE_EXECUTION`: mode resolution from the live backends, scoring on/off the event loop, identical responses inline vs threadpool, in-flight duplicates waiting off the loop, fail-fast `inline` + Redis |
| `test_readiness.py` | `/ready`: Redis outage → `503` and recovery, only configured backends probed, no secrets in the body, `async` mode probing the `redis.asyncio` clients (an async-only outage still drains the replica), hung pings cut off at `FRE_READY_TIMEOUT_S`, pings concurrent, timeout validation |
| `test_revision_verification.py` | Deployed-revision check: `/ready` reports `FRE_REVISION` (validated, lowercase, `null` when unset); the poller passes only on `200` + `ready` + the exact commit, keeps polling through stale, not-ready, missing, malformed and unreachable answers, stops at its deadline, never prints the URL or a non-SHA value; `smoke_test.sh` against a stub server on the old revision fails before scoring; CI/CD wiring |
| `test_preauth_execution.py` | `FRE_SCORE_EXECUTION` for `POST /v2/score`: v2 velocity recorded on/off the loop per mode, `async` awaiting Redis with no worker-pool use, byte-identical v2 responses across inline / threadpool / async (memory and Redis idempotency), `v2:` namespace kept, `503` without idempotency, in-flight duplicates waiting off the loop, claims released on failure |
| `test_idempotency_redis.py` | Shared idempotency (fakeredis): cross-replica replay and `409`, waiting duplicates, lease expiry/takeover, TTL, two API replicas recording velocity once |
| `test_idempotency_redis_async.py` | Async Redis idempotency client (`redis.asyncio`, fakeredis): replays/conflicts across sync and async clients, byte-compatible entries, waiting duplicates that don't block the loop, lease takeover, `WATCH` retries/give-up, `FRE_SCORE_EXECUTION=async` + `FRE_IDEMPOTENCY_BACKEND=redis` API with no worker-pool use, async and threadpool replicas sharing replays, `503` on an in-flight duplicate |
| `test_replay_fixture.py` | Committed synthetic fixture replayed through the real in-process `/v2` app: golden report byte-for-byte, fresh runs identical, only decision-time fields reach the endpoint, full redelivery replays without mutating velocity, same id + different payload → `409`, `--in-process` CLI |
| `test_replay_outputs.py` | All-or-nothing replay outputs through the real `/v2` app and the CLI: a failure mid-run (final error, interrupt, bad row, unreachable API) leaves the previous event log and report byte-for-byte and no staging file; outputs appear only after the last row and match the golden; colliding `--output` / `--report` / dataset paths fail before anything is scored |
| `test_baseline.py` | Amount baseline and paired comparison: threshold semantics, who-flagged-what counts, tied-score average precision vs scikit-learn, undefined metrics `null`, flipped labels and post-event columns never change either policy's flags |
| `test_evaluation.py` | Shared outcome report: counts behind every rate, undefined vs zero, scikit-learn parity, single-class windows stay valid JSON |
| `test_showcase_docs.py` | README replay results match the golden report; README and architecture doc share one diagram |
| `test_rules.py` | Each rule, capping, ordering, configurable thresholds |
| `test_model.py` | Contributions sum to the logit, persistence, schema guards |
| `test_numeric_stress.py` | Numerical stress: every schema-valid extreme (amounts and balances at `0`, `1`, `float max`, all types, overflowed velocity sums) gives finite features, saturation leaves ordinary values bit-for-bit unchanged, LR/GBT artifacts that can overflow are rejected at load, runtime overflow fails closed, near-max requests and poisoned windows score `200` on v1 (LR and GBT) and v2 |
| `test_trees.py` | Gradient-boosted trees: TreeSHAP equals brute-force Shapley values, additivity, scikit-learn export parity, artifact validation, loader dispatch, serving + shadowing |
| `test_scoring.py` | Rules-only vs blended, decisions, stateful velocity, settings |
| `test_rules_floor.py` | Rules floor: blend maths, monotonicity, confident-wrong model cannot approve rule-flagged fraud, shadow and training parity |
| `test_preprocessing.py` | **Leakage tests**: label independence, future invariance, online/offline parity, split gap, forbidden columns |
| `test_train.py` | End-to-end training (logistic and `--model gbt`) on synthetic data, CLI, export parity gate |
| `test_api.py` | v1 endpoints, validation, label rejection, batch limits, metrics |
| `test_preauth_rules.py` | v2 contract rejection, rule scoring, API-key scope, idempotency and v1/v2 state isolation |
| `test_preauth_contract_audit.py` | v2 release gate: no code reachable from `/v2/*` names a post-event field or label; leaks planted in a copy of the package (attribute read, widened schema, borrowed v1 helper, v1 engine) are each found; the audit errors rather than passing when it cannot find the routes |
| `test_metrics.py` | Rule-hit counters, cumulative score histogram, no identifiers in labels |
| `test_thresholds.py` | Alert-budget threshold selection: ties, saturation, ordering, test-window evaluation |
| `test_exact_shares.py` | Review capacities and chronological split sizes match the decimal as written where float arithmetic is off by one |
| `test_drift.py` | PSI maths, score reference round-trip and validation, rolling window, `/metrics` export, label-independent reference from the training window |
| `test_outcomes.py` | Delayed-label join: matched/unknown/duplicate, bounded buffers, rolling precision/recall, `/v1/labels`, labels never change later scores |
| `test_feedback.py` | Feedback log: record round-trip and contract validation, time-ordered deduped dataset without metadata, best-effort writes, logged vector equals the online features end to end |
| `test_train_feedback.py` | Feedback retraining: deduped time-ordered frame without ids, temporal split + embargo + leakage checks, served score as baseline only, candidate loads as a shadow model, CLI guards |
| `test_promote.py` | Promotion gate: default window equals the candidate's unseen test window, overlap with training data is a `LeakageError`, better candidate passes / worse fails with reasons, tolerances, labels never change scores, thin evidence refused (`InsufficientEvidenceError`), CLI exit codes + report; bad artifacts, logs and digest pins exit 2 without a traceback, never as a verdict; report names both artifacts by SHA-256 |
| `test_feature_drift.py` | Quantile binning, feature reference round-trip and `FEATURE_NAMES` guard, monitor pinpoints the moved input, engine observer hook, `/metrics` export, label-independent reference from the training window |

## Docker

```bash
make docker-build && make docker-run       # rules-only
docker compose up --build                  # same, via compose
```

The image is multi-stage and runs as a non-root user. It contains only the serving
dependencies (FastAPI, Uvicorn, Pydantic; no pandas or scikit-learn) and has a built-in
`HEALTHCHECK`. To serve a model, mount `models/` and set
`FRE_MODEL_PATH=/app/models/baseline.json` (and pin it with `FRE_MODEL_SHA256`, see
[Pinning the model artifact](#pinning-the-model-artifact-sha-256)).

## CI/CD and branches

```
feature/*  ──PR──▶  v1  ──promote──▶  staging  ──promote──▶  prod
                    │                  │                      │
                    CI                 CD → GHCR :staging     CD → GHCR :prod :latest :vX
                                       → deploy staging       → approval → deploy production → release
```

- **CI** (`ci.yml`): ruff, mypy, v2 decision-time contract gate, pytest on 3.11–3.13 with coverage gate, dependency audit,
  synthetic training run, Docker build plus container smoke tests (rules-only and with a model).
- **CD** (`cd.yml`): reuses CI as a gate, pushes to GitHub Container Registry, deploys to
  the matching GitHub environment, runs a post-deploy smoke test, and creates a release on prod.
  A run with no deploy target says **publish only, NOT deployed** (or fails, with
  `DEPLOY_REQUIRED=true`); a real deploy is green only if its smoke test passes, and the
  smoke test first waits (bounded) for `/ready` to report the deployed commit, so a rollout
  still serving the previous revision fails ([revision verification](docs/cicd.md#deployed-revision-verification)).
- **Promote** (`promote.yml`): manual button that opens `v1 → staging` or `staging → prod` PRs.

The one-time GitHub settings (environments, approvals, branch protection, deploy webhook)
are in [docs/cicd.md](docs/cicd.md).

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `FRE_REVIEW_THRESHOLD` | `0.5` | Score at/above which → `REVIEW` |
| `FRE_BLOCK_THRESHOLD` | `0.8` | Score at/above which → `BLOCK` |
| `FRE_MODEL_PATH` | unset | Path to a model artifact (logistic or gradient-boosted trees). Unset means rules-only |
| `FRE_MODEL_WEIGHT` | `0.6` | Blend weight of the model vs rules |
| `FRE_RULES_FLOOR` | `0` | Rules as a hard floor under the blend: `risk ≥ floor × rules_score` (0-1) |
| `FRE_EXPLAIN_MODE` | `all` | `all`: model explanations on every response. `flagged`: only on `REVIEW` / `BLOCK` (scores and decisions unchanged; much cheaper with a GBT model) |
| `FRE_SCORE_EXECUTION` | `auto` | Where `POST /v1/score` and `POST /v2/score` run: `inline` on the event loop (no worker-thread hop; in-memory backends only, refused at startup with Redis), `threadpool` in Starlette's worker pool, `auto` = `inline` when the velocity and idempotency stores are both in memory, else `threadpool`; `async` (opt-in) awaits the Redis velocity round trip on the loop with a `redis.asyncio` client (same keys and Lua script as the blocking client) and needs `FRE_VELOCITY_BACKEND=redis`, refused at startup otherwise; with `FRE_IDEMPOTENCY_BACKEND=redis` the idempotency claim/completion is awaited through a `redis.asyncio` client too (same entries as the blocking client). Reported on `/ready` |
| `FRE_VELOCITY_WINDOW_STEPS` | `24` | Velocity look-back (PaySim steps = hours) |
| `FRE_HIGH_AMOUNT_THRESHOLD` | `200000` | Amount at/above which the high-amount rules fire (v1 `R003`, v2 `P002`); finite and ≥ 0, checked at startup |
| `FRE_MAX_BATCH_SIZE` | `1000` | Batch endpoint limit |
| `FRE_MAX_BODY_BYTES` | `2097152` | Max request body (bytes), enforced before JSON parsing: oversized `Content-Length` or streamed bodies get `413`, malformed `Content-Length` gets `400`. Must fit a full batch (~300 B per transaction) |
| `FRE_ENVIRONMENT` | `local` | Reported by `/ready` |
| `FRE_READY_TIMEOUT_S` | `2` | Upper bound (seconds, finite, > 0) on each dependency ping made by `/ready`; a backend slower than this is reported as `error: TimeoutError` and the probe answers `503`. Keep it below the load balancer's probe timeout |
| `FRE_REVISION` | unset (`null` on `/ready`) | Git commit SHA the running image was built from (7–64 hex characters); the Dockerfile sets it from the `GIT_SHA` build arg. `/ready` reports it as `revision`, and CD waits for it to equal the deployed commit ([revision verification](docs/cicd.md#deployed-revision-verification)) |
| `FRE_VELOCITY_BACKEND` | `memory` | `memory` (per process) or `redis` (shared across replicas; needs the `redis` extra) |
| `FRE_REDIS_URL` | `redis://localhost:6379/0` | Redis connection URL for the `redis` backend |
| `FRE_REDIS_KEY_PREFIX` | `fre:velocity` | Namespace for velocity keys in Redis |
| `FRE_REDIS_VELOCITY_ATOMIC` | `lua` | Atomic velocity read-then-write in Redis: `lua` (one script call per event, no retries) or `watch` (`WATCH`/`MULTI` with bounded retries, for servers with scripting disabled) |
| `FRE_SCORE_REFERENCE_PATH` | unset | Training score reference; enables `fre_score_psi` |
| `FRE_FEATURE_REFERENCE_PATH` | unset | Training per-feature reference; enables `fre_feature_psi` |
| `FRE_DRIFT_WINDOW` | `5000` | Live scores / feature vectors in the rolling PSI windows |
| `FRE_DRIFT_MIN_SAMPLES` | `500` | Observations needed before PSI is reported |
| `FRE_MODEL_SHA256` | unset | Pinned SHA-256 of the `FRE_MODEL_PATH` file; startup fails on a mismatch. Requires `FRE_MODEL_PATH` |
| `FRE_SHADOW_MODEL_PATH` | unset | Candidate model scored in shadow mode: same features, never affects the response; compared via `fre_shadow_*` metrics |
| `FRE_SHADOW_MODEL_SHA256` | unset | Pinned SHA-256 of the `FRE_SHADOW_MODEL_PATH` file; startup fails on a mismatch |
| `FRE_LABEL_PENDING_CAPACITY` | `100000` | Served decisions kept awaiting a delayed label (`0` disables `/v1/labels`) |
| `FRE_LABEL_WINDOW` | `5000` | Labelled outcomes in the rolling precision/recall window |
| `FRE_FEEDBACK_LOG_PATH` | unset | JSONL file of served features joined to delayed labels, for retraining |
| `FRE_IDEMPOTENCY_CAPACITY` | `100000` | Recent `transaction_id` results kept so retries replay the original decision (`0` disables, for either backend) |
| `FRE_IDEMPOTENCY_BACKEND` | `memory` | `memory` (per replica) or `redis` (shared across replicas via `FRE_REDIS_URL`; needs the `redis` extra) |
| `FRE_IDEMPOTENCY_TTL_SECONDS` | `86400` | How long the `redis` backend keeps a completed result for replay |
| `FRE_IDEMPOTENCY_KEY_PREFIX` | `fre:idempotency` | Namespace for idempotency keys in Redis (must differ from `FRE_REDIS_KEY_PREFIX`) |
| `FRE_API_KEYS` | unset | Comma-separated API keys required on `/v1/*` and `/v2/*` (Bearer or `x-api-key`; 16-256 chars). Unset leaves scoring open |
| `FRE_LABEL_API_KEYS` | unset | Separate keys for `POST /v1/labels`; unset falls back to `FRE_API_KEYS` |
| `PORT` | `8000` | Container listen port |

Settings are validated once, at startup. A value that does not parse fails with the variable
named (`FRE_MAX_BATCH_SIZE='1.5' is not an integer`), and an out-of-range value (e.g.
`FRE_REVIEW_THRESHOLD` above `FRE_BLOCK_THRESHOLD`) refuses to start; the stream CLI reports
either as a usage error (exit status 2). Blank values mean the default.

## Project layout

```
.
├── src/fraud_engine/
│   ├── api.py             FastAPI app (create_app factory)
│   ├── auth.py            Optional API-key auth middleware (score / labels scopes)
│   ├── limits.py          Request body size limit, enforced before JSON parsing
│   ├── request_id.py      Pure ASGI middleware: x-request-id on every response
│   ├── request_ids.py     Validation of the untrusted x-request-id header
│   ├── http_metrics.py    HTTP response metrics by route template and status
│   ├── scoring.py         RiskEngine: features → rules → model → decision
│   ├── features.py        Shared online/offline feature code
│   ├── state.py           Point-in-time VelocityStore + backend factory
│   ├── state_redis.py     Redis-backed VelocityStore (optional extra)
│   ├── state_redis_async.py  redis.asyncio velocity client (FRE_SCORE_EXECUTION=async)
│   ├── idempotency.py     Per-transaction_id replay cache + backend factory
│   ├── execution.py       Inline (event-loop) vs threadpool /v1/score execution
│   ├── idempotency_redis.py  Shared Redis idempotency store (optional extra)
│   ├── idempotency_redis_async.py  redis.asyncio idempotency client (FRE_SCORE_EXECUTION=async)
│   ├── rules.py           Retrospective rulebook R001–R008
│   ├── preauth.py         Pre-authorisation feature contract (fields known before authorisation)
│   ├── preauth_rules.py   Decision-time v2 rulebook P001–P006
│   ├── model.py           Pure-Python logistic baseline + exact explanations
│   ├── trees.py           Pure-Python gradient-boosted trees + exact TreeSHAP
│   ├── artifacts.py       Model artifact loader (dispatch on model_type)
│   ├── stream.py          Streaming consumer (Kafka / JSONL), dead letters, rebalance hooks
│   ├── paysim_audit.py    PaySim data-quality gate + SHA-256 / size pin
│   ├── paysim_fields.py   One strict PaySim cell grammar for the gate and the replay
│   ├── preprocessing.py   Leakage-safe PaySim pipeline + checks
│   ├── train.py           Training CLI
│   ├── evaluation.py      Shared offline metrics: counts + rates, undefined = null
│   ├── calibration.py     Brier score, ECE and reliability bins on the test window
│   ├── thresholds.py      Review / block thresholds chosen from an alert budget on validation
│   ├── alert_budget.py    Precision / recall at a fixed review capacity
│   ├── average_precision.py  Tie-aware average precision
│   ├── temporal_holdout.py   Point-in-time split planner with embargo
│   ├── holdout_metrics.py    Per-partition alert-budget metrics on a holdout
│   ├── holdout_cli.py     CLI: evaluate supplied scores on a temporal holdout
│   ├── baseline.py        Fixed amount-threshold baseline the v2 replay is compared with
│   ├── promote.py         Offline promotion gate: candidate vs live on labelled feedback
│   ├── synthetic.py       PaySim-shaped generator for CI
│   ├── schemas.py         Pydantic request/response models
│   ├── metrics.py         Prometheus-format metrics
│   ├── drift.py           Score reference + rolling PSI drift monitor
│   ├── feature_drift.py   Per-feature quantile reference + rolling feature PSI
│   ├── outcomes.py        Delayed-label join + rolling precision/recall
│   ├── feedback.py        Labelled feedback log (served features + label) for retraining
│   └── config.py          FRE_* settings
├── tests/                 Unit, leakage and API tests
├── docs/                  Dataset, leakage plan, architecture, CI/CD
├── scripts/
│   ├── replay_paysim_preauth.py  Chronological v2 replay + baseline comparison report
│   ├── audit_preauth_contract.py Release gate: /v2 code must not name post-event fields
│   ├── temporal_windows.py       Purged chronological evaluation windows
│   ├── latency_benchmark.py      Bounded local HTTP load probe
│   ├── deploy.sh                 CD deploy step: deployed or publish-only, never silent
│   ├── wait_for_revision.py      Poll /ready until the expected revision serves
│   ├── smoke_test.sh             Smoke-test a running API
│   └── sample_*.json             Sample v1 / v2 payloads
├── .github/workflows/     ci.yml, cd.yml, promote.yml
├── Dockerfile, docker-compose.yml, Makefile, pyproject.toml
└── data/, models/         Git-ignored (dataset + artifacts)
```

## Roadmap

- [x] Redis-backed `VelocityStore` for multi-replica deployments (`FRE_VELOCITY_BACKEND=redis`)
- [x] Gradient-boosted model with exact TreeSHAP explanations (`--model gbt`, pure-Python serving)
- [x] Rules as a hard score floor for the model blend (`FRE_RULES_FLOOR`, `--rules-floor`)
- [x] Threshold selection from an alert budget on a validation window (`--review-budget` / `--block-budget`)
- [x] Probability calibration report on the test window: Brier score / skill, ECE and reliability bins (`calibration` in the training metrics JSON)
- [x] One reporting contract for every offline evaluator (training, alert budgets, temporal holdout, promotion gate, replay): counts beside each rate, undefined metrics `null` instead of `0` (`fraud_engine.evaluation`)
  - [x] Exact review capacities and split sizes: shares are computed on the decimal as written, so a 7% budget on 100 payments is 7 alerts, not the 8 that float rounding gives (`share_of`); configurable budgets and clean failures in the holdout CLI (`--budget`, exit status 2)
- [x] Kafka consumer mode for streaming ingestion (consume + produce-back: `--output-topic`; stream metrics: `--metrics-file`; consumer-group rebalance hooks: `RebalanceListener`)
  - [x] Graceful SIGTERM / SIGINT shutdown: finish and commit the message in hand, close the consumer (prompt group leave), flush metrics; a second signal exits at once (`ShutdownSignal`, `consume_and_close`)
  - [x] Idempotent redelivery: an at-least-once redelivered `transaction_id` re-emits its original result without re-recording velocity; same id + different payload is dead-lettered as `conflict` (same `FRE_IDEMPOTENCY_*` store as the API, `fre_stream_replayed_total`)
- [x] Monitoring metrics: per-rule hit counts and risk-score histogram on `/metrics`
- [x] Drift detection: PSI of live score distribution vs the training window (`fre_score_psi`, example alert rule)
- [x] Feature-level drift: PSI per input feature (`FRE_FEATURE_REFERENCE_PATH`, `fre_feature_psi{feature}`)
- [x] Label-delayed performance monitoring (`POST /v1/labels`, `fre_label_precision` / `fre_label_recall`)
- [x] Shadow model deployments (`FRE_SHADOW_MODEL_PATH`, `fre_shadow_*` agreement metrics)
- [x] Delayed-label feedback loop
  - [x] Capture: served features joined to delayed labels in a JSONL log (`FRE_FEEDBACK_LOG_PATH`, `read_feedback` / `feedback_dataset`)
  - [x] Retrain from the feedback log (`train --feedback`) and deploy the result as a shadow model (`FRE_SHADOW_MODEL_PATH`)
  - [x] Promotion gate: candidate vs live on the unseen, labelled tail of the feedback log (`python -m fraud_engine.promote`, exit code = verdict)
    - [x] Fail-closed gate semantics: exit `1` only for FAIL / too little evidence (`InsufficientEvidenceError`); missing, malformed or digest-mismatched artifacts, a corrupt feedback log or an artifact without a recorded split exit `2` with one error line instead of a traceback read as a verdict; optional digest pins and the scored artifacts' SHA-256 in the report (`--live-sha256`, `--candidate-sha256`, `artifacts`)
- [x] Fail-fast configuration: unparseable `FRE_*` values name the variable (`ConfigError`), `FRE_HIGH_AMOUNT_THRESHOLD` is range-checked at startup instead of failing every `/v2/score` request, and the stream CLI exits 2 with a usage error instead of a traceback
- [x] Request body size limit enforced before JSON parsing (`FRE_MAX_BODY_BYTES`, `413` / `400`)
- [x] Bounded in-memory velocity state: idle account keys evicted once outside the window, snapshot-exact (`fre_velocity_keys`, `fre_velocity_evicted_keys_total`)
- [x] Idempotent scoring per `transaction_id`: retries replay the original result without re-recording velocity; reused id + different payload → `409` (`FRE_IDEMPOTENCY_CAPACITY`, `fre_idempotent_replays_total`)
- [x] Atomic velocity read-then-write (`snapshot_and_record`): concurrent bursts on one account can't share a stale snapshot (in-memory lock; Redis Lua script by default, or `WATCH`/`MULTI` with bounded retries)
- [x] Shared idempotency across replicas: Redis `SET NX` claims with a lease, compare-and-set completion, TTL retention (`FRE_IDEMPOTENCY_BACKEND=redis`, `fre_idempotency_lease_lost_total`)
- [x] Dependency-aware readiness: `/ready` pings the Redis velocity / idempotency backends and returns `503 not_ready` while one is unreachable (no secrets in the probe body)
  - [x] Probes the `redis.asyncio` clients serving `FRE_SCORE_EXECUTION=async` too, concurrently, each ping bounded by `FRE_READY_TIMEOUT_S` (a hung Redis can't hang the probe)
- [x] Optional API-key authentication before body parsing for v1 and v2 scoring, with a separate scope for delayed labels (`FRE_API_KEYS`, `FRE_LABEL_API_KEYS`, `fre_auth_failures_total`)
- [x] Isolated pre-authorisation v2 rules endpoint with strict request schema, separate velocity/idempotency namespaces and a published rulebook (`POST /v2/score`, `GET /v2/rules`)
  - [x] Decision-time contract gate: CI follows every call from the `/v2/*` handlers and fails if any code names a post-event field or label, with the call path (`make audit-contract`; the earlier audit covered v1 only and missed attribute reads)
  - [x] Reproducible replay run manifest: dataset SHA-256 / size / step range, replay parameters, served rulebook digest, model versions and git revision in the PaySim replay report, no timestamps or secrets ([#77](https://github.com/Csaf111/realtime-fraud-risk-engine/issues/77), slice 1)
  - [x] Fixture-backed integration through the real app: committed synthetic fixture, `--in-process` replay against a fresh `/v2` app with isolated state (`make replay-fixture`), golden report checked byte-for-byte in CI, redelivery and `409` conflict through the served path ([#77](https://github.com/Csaf111/realtime-fraud-risk-engine/issues/77), slice 2)
  - [x] All-or-nothing replay outputs: the event log and report are staged beside their targets and renamed into place only after the last row (report last), so a failed or interrupted rerun leaves the previous run's files untouched and no partial log; an `--output` / `--report` that resolves to the dataset or to each other fails before anything is scored (`staged_output`, `check_output_paths`)
  - [x] Explicit transport-failure semantics for the replay: bounded retries with backoff on `429`/`502`/`503`/`504`, connection errors and timeouts, resending the identical payload so idempotency absorbs a lost-after-commit response; other errors and exhausted retries fail closed with no report (`--max-attempts`, `--retry-backoff`, `--timeout`, `manifest.replay.retry`) ([#77](https://github.com/Csaf111/realtime-fraud-risk-engine/issues/77), slice 3)
  - [x] Value-weighted outcomes in the replay report: fraud value flagged / missed (`value_recall`) and legitimate value held up (`legitimate_value_flag_rate`, the customer-friction cost) with payment counts, overall, per transaction type and for the baseline; exact decimal sums (`value_report`, `value`)
  - [x] Decision-time baseline comparison in the replay report: one fixed amount rule on the same payments, counts of fraud and legitimate payments flagged by both / either / neither policy, and tie-aware average precision overall and per transaction type (`--baseline-amount`, `baseline_comparison`) ([#77](https://github.com/Csaf111/realtime-fraud-risk-engine/issues/77), baseline slice)
- [x] Decision-tier outcomes in the replay report: payments, share, fraud rate (precision for REVIEW / BLOCK, false omission rate for APPROVE) and fraud / legitimate value inside each of APPROVE, REVIEW and BLOCK, with Wilson intervals, so the hard-decline tier is no longer hidden inside "flagged" (`by_decision`, `decision_tier_report`)
- [x] Per-rule attribution in the replay report: for each v2 rule, firings and fire rate, fraud among its firings (hit precision), share of all fraud and fraud value it touched, and its APPROVE / REVIEW / BLOCK split, with Wilson intervals; the replay fails closed on missing or malformed `rule_hits` or a rule outside the pinned rulebook, and the event log records each row's `rule_codes` (`by_rule`, `rule_attribution_report`)
- [x] Value-weighted and per-transaction-type outcomes in the training report, matching the replay report's contract: fraud value flagged / legitimate value held up and every metric per type, for the model and the rules-only baseline; raw `amount` / `type` carried as evaluation-only frame columns that `leakage_checks` refuses as features (`value`, `by_transaction_type`, `EVAL_COLUMNS`)
- [x] Time-slice stability in the replay report: counts, rates, Wilson intervals and value outcomes per window of `--slice-steps` steps (default one simulated day), empty windows listed, and the lowest / highest defined precision, recall and review rate across windows with where they occurred (`by_time_slice`, `time_slice_report`; the time-slice stability item of [ADR-001](docs/adr-001-preauthorisation-contract.md#migration-acceptance-criteria))
- [x] Uncertainty beside every rate: 95% Wilson score intervals for prevalence, review rate, precision and recall in training metrics and the replay report (policy, baseline, per type), `null` exactly when the rate is (`confidence_95`, `wilson_interval`; the uncertainty part of [#96](https://github.com/Csaf111/realtime-fraud-risk-engine/issues/96)'s report spec, which needs no dataset)
- [x] Operating points in the replay report: for every distinct observed `risk_score`, what "flag if score ≥ threshold" would have done (counts, rates, Wilson intervals and value outcomes, ties never split), with the cut-off that reproduces the served decisions marked, counted in one sorted pass (`operating_points`, `operating_point_report`)
- [ ] Full-dataset PaySim benchmark of the v2 pre-authorisation policy ([#96](https://github.com/Csaf111/realtime-fraud-risk-engine/issues/96); needs the Kaggle download, which CI and the daily runs do not have)
  - [x] Dataset provenance pin: the data-quality audit hashes the exact bytes it parses in the same pass and records `dataset.sha256` / `size_bytes` (same convention as the replay manifest); `--expect-sha256` / `--expect-size` (`make audit-paysim PAYSIM_SHA256=…`) fail closed with exit 2 on a different download, a truncated file or an edited copy, reported as the wrong file rather than as its first odd row (`DatasetProvenanceError`)
  - [x] One field grammar for the gate and the replay: `step`, money and label cells are parsed by one strict definition, so the gate and the replay accept and refuse exactly the same cells and every accepted cell reads as the same number in pandas (training); `1_000`, `+5`, ` 12` and non-ASCII digits, which `float()` / `int()` took, now fail at the gate instead of later in training or silently in the replay (`fraud_engine.paysim_fields`)
- [x] Overflow-safe numerics: features saturate at `±float max` so schema-valid near-max amounts/balances (or a velocity window summing past it) can't make an account or destination return `500`; artifacts that can overflow the log-odds are rejected at load, runtime overflow fails closed
- [x] Model artifact integrity pinning: SHA-256 verified on the exact loaded bytes, fail-fast on mismatch, digest on `/ready` (`FRE_MODEL_SHA256`, `FRE_SHADOW_MODEL_SHA256`)
- [x] HTTP response metrics for every status, including pre-handler rejections, with bounded route-template labels (`fre_http_responses_total{route,status}`, `fre_http_request_duration_ms{route}`)
- [x] Latency
  - [x] Pure ASGI request-id middleware (drops `BaseHTTPMiddleware` from the hot path) and explanations only for flagged decisions (`FRE_EXPLAIN_MODE=flagged`)
  - [x] Async `/v1/score`
    - [x] In-memory state: scored inline on the event loop, no worker-thread hop; a duplicate id still in flight waits in the pool, never on the loop (`FRE_SCORE_EXECUTION=auto|inline|threadpool`)
    - [x] Async Redis clients for the shared velocity / idempotency backends
      - [x] Velocity: `AsyncRedisVelocityStore` (`redis.asyncio`, byte-identical keys/Lua script, sync and async writers share state) and `FRE_SCORE_EXECUTION=async` for `/v1/score` with in-memory idempotency
      - [x] Idempotency: `AsyncRedisIdempotencyStore` (`redis.asyncio`, same entries/lease/token CAS as the blocking client, shared counters), so `async` also covers `FRE_IDEMPOTENCY_BACKEND=redis` with no worker-pool hop
  - [x] Same execution modes for `/v2/score`: pre-authorisation scoring inline on the loop with in-memory state, awaited on `redis.asyncio` clients with `FRE_SCORE_EXECUTION=async` (same `v2:` namespaces, idempotency and `409`/`503` contract)
  - [x] Single-round-trip Redis velocity update (Lua script instead of `WATCH`/`MULTI` retries; `FRE_REDIS_VELOCITY_ATOMIC=lua|watch`)
- [x] Reviewer navigation kept honest by tests: a [documentation map](#documentation) listing every page in `docs/`, a project layout naming every module and script, and a check that every relative link and heading anchor in the README and `docs/` resolves (`tests/test_showcase_docs.py`)
- [x] Fail-closed CD deploy semantics ([#99](https://github.com/Csaf111/realtime-fraud-risk-engine/issues/99)): a run without a deploy target is labelled publish-only (or fails with `DEPLOY_REQUIRED=true`), a webhook without a health-check URL is refused before deploying, a real deploy must pass its smoke test, the webhook URL never reaches logs or argv (`scripts/deploy.sh`); `actionlint` + `shellcheck` in CI
  - [x] Deployed-revision verification ([#102](https://github.com/Csaf111/realtime-fraud-risk-engine/issues/102)): the image bakes its commit into `FRE_REVISION`, `/ready` reports it as `revision`, and the post-deploy smoke test polls `/ready` with a bounded timeout until that exact commit is serving and ready, so an asynchronous rollout still on the previous revision fails the deploy instead of passing on the old service; same check in staging, production and the CI Docker job (`scripts/wait_for_revision.py`, `ROLLOUT_TIMEOUT_S`)

## Acknowledgements

PaySim: E. A. Lopez-Rojas, A. Elmir, S. Axelsson, *PaySim: A financial mobile money
simulator for fraud detection*, EMSS 2016. Dataset on Kaggle under CC BY-SA 4.0.

## Licence

MIT. See [LICENSE](LICENSE).
