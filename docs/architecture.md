# Architecture

## 1. System context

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

The same diagram opens the [README](../README.md#start-here); a test keeps the two identical.
v1 and v2 share the store implementations, never state: v2 keys carry a `v2:` prefix. Labels
only ever flow into monitoring, the feedback log and offline evaluation, never into a live score.

## 2. Request flow

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant A as API (FastAPI)
    participant E as RiskEngine
    participant S as VelocityStore
    participant R as Rules
    participant M as Model (optional)

    C->>A: POST /v1/score {transaction}
    opt FRE_API_KEYS set
        A-->>C: 401 if the API key is missing / invalid (before the body is read)
    end
    A->>A: Pydantic validation (rejects isFraud / unknown fields → 422)
    opt transaction_id seen before (IdempotencyCache)
        A-->>C: 200 original result (x-idempotent-replay), or 409 if the payload differs
    end
    A->>E: score(txn)
    E->>S: snapshot_and_record(nameOrig, nameDest, step, amount)
    Note right of S: Atomic: snapshot of events BEFORE this one,<br/>then record it
    S-->>E: VelocitySnapshot
    E->>E: compute_features(txn, snapshot)
    E->>R: evaluate_rules(txn, snapshot)
    R-->>E: rules_score, hits
    opt model loaded
        E->>M: explain(features)
        M-->>E: probability, top contributions
        E->>E: risk = w·model + (1−w)·rules
    end
    E->>E: decision via thresholds (APPROVE / REVIEW / BLOCK)
    E-->>A: RiskResult
    A-->>C: 200 {risk_score, decision, reasons, rule_hits, top_features, latency_ms}
```

## 2.1 Pre-authorisation v2 request path

`POST /v2/score` is a separate rules-only path. It does not call the v1
`RiskEngine`, load the retrospective model artifact, or use the v1 feature
vector.

```mermaid
sequenceDiagram
    participant C as Payment client
    participant A as FastAPI
    participant I as Idempotency store
    participant S as Velocity store
    participant P as PreAuth rules v2
    C->>A: POST /v2/score (available_balance, amount, type, accounts, step)
    opt FRE_API_KEYS configured
        A-->>C: 401 for missing / invalid score key, before body parsing
    end
    A->>A: Validate strict PreAuthTransaction (unknown / post-event fields → 422)
    A->>I: Claim v2:<transaction_id>
    alt Same id and payload already scored
        I-->>A: Original RiskResult
        A-->>C: 200 + x-idempotent-replay
    else New transaction
        A->>S: Atomic snapshot-and-record using v2:<account> keys
        S-->>A: Prior-only VelocitySnapshot
        A->>P: Evaluate P001–P006
        P-->>A: Heuristic score + reason codes
        A->>I: Complete idempotency claim
        A-->>C: RiskResult (model_score = null)
    end
```

The caller must supply `available_balance` from a sufficiently fresh ledger
snapshot. PaySim's `oldbalanceOrg` is only an offline proxy. The v2 account
and idempotency namespaces prevent retrospective v1 traffic from contaminating
v2 velocity or replay keys. See [the v2 contract](preauthorisation-v2.md) for
the rulebook, request example, authentication, limitations and release gates.

## 3. Offline training pipeline (leakage-safe)

```mermaid
flowchart TD
    csv[("PaySim CSV<br/>data/raw/paysim.csv")] --> gate{"paysim_audit<br/>rows + SHA-256 / size pin"}
    gate -- "mismatch or bad row" --> gfail["exit 2, no report ✗"]
    gate -- ok --> load["load_paysim<br/>+ validate_schema"]
    load --> drop["Drop isFlaggedFraud"]
    drop --> sort["Sort by step (stable)"]
    sort --> replay["Stream replay<br/>VelocityStore + compute_features<br/>(same code as API)"]
    replay --> split["temporal_split<br/>train | gap | test"]
    split --> checks{"leakage_checks"}
    checks -- violation --> fail["LeakageError ✗"]
    checks -- ok --> scale["fit_standardiser(train only)"]
    scale --> fit["LogisticRegression<br/>class_weight=balanced"]
    checks -- "ok, --model gbt" --> gbt["GradientBoostingClassifier<br/>balanced sample weights"]
    gbt --> parity{"export parity<br/>vs sklearn log-odds"}
    parity -- ok --> eval
    fit --> eval["Evaluate on test<br/>model vs rules-only<br/>counts · value · per type"]
    eval --> art[("models/baseline.json<br/>+ metrics.json<br/>+ score_reference.json")]
    art -. "FRE_MODEL_PATH<br/>+ FRE_MODEL_SHA256 pin" .-> serve["API / container"]
```

Both ends are pinned. On the way in, the [data-quality gate](paysim-data-quality-gate.md)
hashes the exact bytes it validates and, given `--expect-sha256` / `--expect-size`, refuses a
copy that is not the recorded one (`make audit-paysim PAYSIM_SHA256=…`); the replay manifest
records the same digest. The serving side verifies the artifact's SHA-256 against `FRE_MODEL_SHA256` (and
`FRE_SHADOW_MODEL_SHA256`) on the bytes it parses, and refuses to start on a mismatch.
`/ready` exposes the loaded digests so a rollout can be checked replica by replica.

## 4. Scoring and explainability

```mermaid
flowchart LR
    txn["Transaction"] --> F["17 features"]
    txn --> RB["Rules<br/>points → rules_score ∈ [0,1]"]
    F --> LR["Logistic regression<br/>contribution_i = coef_i · z_i<br/>or GBT + TreeSHAP"]
    LR --> P["p(fraud)"]
    RB --> B(("Blend<br/>w = FRE_MODEL_WEIGHT<br/>floor = FRE_RULES_FLOOR · rules"))
    P --> B
    B --> D{"Thresholds"}
    D -- "< review" --> AP["APPROVE"]
    D -- "≥ review" --> RV["REVIEW"]
    D -- "≥ block" --> BL["BLOCK"]
    RB --> X["reasons[]"]
    LR --> X
```

The logistic model is linear in standardised features, so each feature's log-odds
contribution is exact, not a SHAP-style approximation. The optional gradient-boosted tree
model (`fraud_engine/trees.py`) explains with exact path-dependent TreeSHAP, computed in pure
Python: contributions still sum to the log-odds, minus the training-window expectation.
Both models consume the same `compute_features` output, so the leakage guarantees and
online/offline parity are identical. Rule hits carry stable codes that analysts can look up via
`GET /v1/rules`.

### Shadow models

Setting `FRE_SHADOW_MODEL_PATH` loads a second (candidate) artifact that is scored on every
live request **after** the primary result is built. It reuses the exact feature vector and
rules score the primary path computed from the pre-event velocity snapshot, so it cannot see
the current event or anything later, and the event is still recorded in the velocity store
exactly once. Its score uses the same `blend_risk` and thresholds as the primary path.

The shadow verdict never appears in the response and never changes the decision. It only
feeds aggregate `fre_shadow_*` metrics (decision counts, a live-vs-shadow disagreement
matrix, mean absolute score delta, extra latency). Exceptions or non-finite outputs from the
candidate are logged and counted in `fre_shadow_errors_total`; the request still succeeds.
A malformed shadow artifact fails startup, so a bad rollout is caught by readiness rather
than silently running without the comparison. The streaming consumer scores without a
shadow comparison for now.

Shadow metrics measure disagreement, not correctness. Once delayed labels arrive,
`python -m fraud_engine.promote` replays the feedback log's unseen tail (after every
model's training window + embargo) through the live and candidate artifacts and exits 0
only if the candidate's PR-AUC and recall are within the configured tolerance of live.
Exit 1 means FAIL or too little labelled evidence; exit 2 means the gate could not run (a
missing, malformed or digest-mismatched artifact, a corrupt feedback log, a window
overlapping training data) and is never read as a verdict. The report names both artifacts
by the SHA-256 of the bytes scored (`--live-sha256` / `--candidate-sha256` pin them).
Promotion itself (swapping `FRE_MODEL_PATH`) stays a manual, reviewed step.

## 5. CI/CD and branch promotion

```mermaid
flowchart LR
    dev["feature branch"] -- PR --> v1["v1<br/>(integration, default)"]
    v1 -- "Promote PR" --> stg["staging"]
    stg -- "Promote PR" --> prod["prod"]

    v1 -. push .-> CI["CI<br/>lint · mypy · v2 contract gate · tests 3.11–3.13<br/>synthetic training · Docker smoke"]
    stg -. push .-> CDs["CD: CI gate → GHCR :staging → deploy staging"]
    prod -. push .-> CDp["CD: CI gate → GHCR :prod/:latest/:vX → approval → deploy production → release"]
```

## 6. Scaling notes

| Concern | Today (starter) | Next step |
|---|---|---|
| Velocity state | In-process deques by default (idle account keys evicted once every event has left the window, so memory tracks active accounts, not all accounts ever seen; parity-tested against a non-evicting store); `FRE_VELOCITY_BACKEND=redis` shares Redis sorted sets keyed by account (same interface, parity-tested) | Snapshot+record is atomic (lock / one Lua script call, or `WATCH`-`MULTI`); per-account partitioning still needed for a defined order *within* a step |
| Model | JSON coefficients, pure-Python inference (~µs) | Gradient-boosted trees + TreeSHAP (`--model gbt`); rules as a hard floor via `FRE_RULES_FLOOR` |
| Retries | Idempotent per `transaction_id`: bounded in-memory replay cache per replica (`FRE_IDEMPOTENCY_CAPACITY`), or shared across replicas with `FRE_IDEMPOTENCY_BACKEND=redis` (`SET NX` lease claims, compare-and-set completion, TTL retention), so a retry landing on any replica replays instead of re-recording velocity | The Kafka consumer uses the same store, so a redelivered message re-emits its original result; sinks should still dedupe on `transaction_id` because delivery is at-least-once |
| Throughput | Single uvicorn worker; `/v1/score` and `/v2/score` run inline on the event loop when all state is in memory (`FRE_SCORE_EXECUTION=auto`), in the worker pool with Redis backends (or awaited on the loop with the `redis.asyncio` velocity and idempotency clients via opt-in `FRE_SCORE_EXECUTION=async`); `/ready` returns `503` while a configured Redis backend is unreachable, so a load balancer drains that replica | Horizontal replicas behind a load balancer with the Redis velocity backend |
| Ingestion | Synchronous HTTP; `fraud_engine.stream` consumes a Kafka topic and produces results/dead letters back to topics (at-least-once), with consumer-group rebalance hooks, graceful SIGTERM shutdown and textfile metrics | Per-partition watermarks; consumer lag in the metrics file |
| Feedback | `POST /v1/labels` joins labels to served decisions; optional JSONL feedback log of served features + labels; `train --feedback` retrains a candidate for shadow deployment; `fraud_engine.promote` gates candidate vs live on the unseen labelled tail | Scheduled retrain + gate in CI |
| Monitoring | Counters, latency and score histograms, per-rule hits, rolling score PSI and per-feature PSI vs training references, delayed-label precision/recall | The same decision and label metrics for v2 traffic, which v1's exclude by design |
