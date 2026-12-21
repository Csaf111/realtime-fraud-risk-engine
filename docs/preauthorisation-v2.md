# Pre-authorisation v2 scoring contract

## Endpoint

`POST /v2/score` is a separate rules-only scorer. It does not call the v1
`RiskEngine.score_detailed`, load the v1 model artifact, or reuse the v1
feature vector. This prevents a retrospective PaySim model from being
silently applied to an authorisation decision.

A non-empty `transaction_id` is required. It is the idempotency key for the payment attempt.

Example request:

```json
{
  "transaction_id": "txn-123",
  "step": 10,
  "type": "TRANSFER",
  "amount": 1000.0,
  "nameOrig": "C10001",
  "available_balance": 2500.0,
  "nameDest": "C20002"
}
```

`available_balance` must be sourced from an authoritative ledger snapshot
available before funds move. The caller must define and enforce its freshness
and consistency requirements. PaySim's `oldbalanceOrg` is used only as a
pre-debit proxy during offline replay; it is not evidence of a live ledger
integration.

The Pydantic request model rejects unknown fields. In particular, it rejects
`newbalanceOrig`, `newbalanceDest`, `oldbalanceDest`, `isFraud` and
`isFlaggedFraud`. A valid request returns the shared `RiskResult` response
shape with `model_version=preauth-rules-v2.1`, `model_score=null`, and
P-prefixed rule reasons.

The schema stops these fields arriving. The [contract audit](preauth-contract-audit.md)
(`make audit-contract`, a CI step) stops the code from starting to use them: it follows every
call from the `/v2/*` handlers and fails if any of it names one.

## Rulebook

| Code | Signal | Points |
|---|---|---:|
| P001 | TRANSFER or CASH_OUT category | 15 |
| P002 | Amount at or above `FRE_HIGH_AMOUNT_THRESHOLD` | 15 |
| P003 | Requested debit exceeds available balance | 30 |
| P004 | Requested debit consumes at least 95% of available balance | 20 |
| P005 | At least three prior origin transactions in the velocity window | 10 |
| P006 | At least five prior inbound transactions at the destination | 15 |

Points are capped at 100 and divided by 100 to produce a heuristic priority
score. It is not a calibrated fraud probability. The configured review/block
thresholds map that score to `APPROVE`, `REVIEW` or `BLOCK`. P003 is an
insufficient-funds signal; the payment ledger remains authoritative for
funds availability and must enforce its own debit controls.

The complete rulebook is available from `GET /v2/rules`.

## State and idempotency

- Velocity is read before the current event is recorded, using the same atomic
  snapshot-and-record backend as v1.
- v2 account keys are prefixed with `v2:`. Retrospective v1 requests therefore
  cannot inflate or otherwise alter v2 velocity windows.
- Every request requires `transaction_id` and uses the existing memory or Redis
  idempotency backend. The cache key is namespaced as `v2:<transaction_id>`, so
  identical identifiers in v1 and v2 do not collide.
- A same-id/same-payload retry returns the original response and
  `x-idempotent-replay: true` without recording velocity again. A reused id
  with a different payload returns `409`; a concurrent in-flight duplicate
  waits and can return `503` with `Retry-After: 1`.
- If idempotency is disabled with `FRE_IDEMPOTENCY_CAPACITY=0`, v2 returns
  `503` and does not record velocity. It never silently falls back to
  non-idempotent scoring.

The velocity namespace is process-local with the memory backend and shared
across replicas with Redis. A production integration must preserve ordering
for each account and must not assume that atomic velocity storage makes the
external ledger balance read atomic with the risk decision.

## Security and data handling

- Use opaque, pseudonymous account tokens for `nameOrig` and `nameDest`;
  never send customer names, card numbers or raw bank-account identifiers.
  These values become velocity-store keys.
- Use a high-entropy `transaction_id` that is unique per payment attempt.
  Do not encode customer data in it. The idempotency cache retains the result
  according to its configured capacity/TTL.
- Terminate TLS at a trusted gateway, keep API keys in a secret manager, rotate
  keys with overlap, and apply network-level rate limits and request logging
  that excludes payloads and credentials.
- The balance snapshot must be authorised for the requesting customer and
  sufficiently fresh. The scoring service does not authenticate a caller's
  entitlement to a ledger account or atomically reserve funds.

## Authentication and observability

All `/v2/*` paths use the scoring API-key scope (`FRE_API_KEYS`) and are
authenticated before request-body parsing when keys are configured. The
label-only scope (`FRE_LABEL_API_KEYS`) cannot call v2 scoring. Local
development remains open when no keys are configured.

The endpoint increments the request counter
`fre_requests_total{endpoint="score_v2"}` and HTTP route/status/latency
metrics. It is deliberately excluded from v1 decision, model-drift and
delayed-label metrics because the v2 rules-only scorer is a different
decision system. Idempotency cache metrics are shared and include both
versions.

## Execution mode

`/v2/score` honours `FRE_SCORE_EXECUTION` exactly like `/v1/score`. With
in-memory velocity and idempotency (`auto` / `inline`) the rules run inline
on the event loop with no worker-thread hop; a duplicate `transaction_id`
still in flight waits for its claim in the worker pool, never on the loop.
`threadpool` keeps the blocking path. `async` (Redis velocity) awaits the
`v2:`-namespaced snapshot-and-record, and with `FRE_IDEMPOTENCY_BACKEND=redis`
the `v2:` idempotency claim and completion, on `redis.asyncio` clients that
share keys with the blocking clients. The mode changes only where the code
runs: namespaces, the prior-only snapshot, the rulebook and the `409` / `503`
contract are identical, and responses are byte-for-byte equal across modes
(`tests/test_preauth_execution.py`).

## Limitations and release gates

- The rules are deterministic heuristics, not a trained or calibrated model.
- PaySim is synthetic and contains simulator artefacts. It cannot establish
  live fraud efficacy or represent a real ledger integration.
- The current endpoint uses an integer event-time step. A real integration
  needs a trusted event timestamp/sequence and an explicit late-event policy.
- Velocity state is separate from v1, but balance retrieval and velocity
  recording are not a distributed transaction with the payment ledger.
- Before a payment-authorisation pilot, validate account-level ordering,
  Redis failover, idempotency retention, concurrency, latency under load,
  ledger-balance freshness, and operational alert budgets.

This endpoint is an engineering demonstration of a safer decision-time
contract, not a production payment authorisation system.
