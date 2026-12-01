# Pre-authorisation v2 rules-only endpoint

`POST /v2/score` is a deliberately isolated, **rules-only** baseline. It
accepts the transaction type, amount, origin available balance, account IDs,
step and optional transaction ID. It rejects PaySim post-event fields
(`newbalanceOrig`, `newbalanceDest`), labels and any other unknown fields
with HTTP 422. The old v1 endpoint is unchanged for compatibility and must
not be treated as an authorisation-grade fraud model.

## Example

```bash
curl -X POST localhost:8000/v2/score -H 'Content-Type: application/json' \
  -d '{"transaction_id":"demo","step":10,"type":"TRANSFER","amount":1000,"nameOrig":"C1","oldbalanceOrg":1000,"nameDest":"C2"}'
```

Response follows the existing `RiskResult` contract, with
`model_version=preauth-rules-v2.0`, `model_score=null` and P-prefixed
reason codes. The score is a **heuristic priority score, not a calibrated
probability**. Rules use only the request and the velocity snapshot taken
before recording the transaction; snapshot and record happen atomically
(`snapshot_and_record`, as on v1). The in-memory/Redis velocity store is shared
with v1. v2 has no idempotent replay yet, so a retried v2 request records its
velocity twice.

The scorer lives in `src/fraud_engine/preauth_rules.py` (tests:
`tests/test_preauth_rules.py`). It is separate from `src/fraud_engine/preauth.py`,
the pre-authorisation *feature contract* for a future v2 model (see
`docs/adr-001-preauthorisation-contract.md`).

## Authentication and metrics

- With `FRE_API_KEYS` set, every `/v2/*` path needs a scoring key, exactly like
  `/v1/*` (deny by default; label-only keys are rejected).
- v2 results are kept out of the v1 decision, score-histogram, drift and label
  metrics, because v2 has its own rulebook. Traffic and latency are exported as
  `fre_requests_total{endpoint="score_v2"}` and `fre_http_*{route="/v2/score"}`.

## Engineering trade-offs and next gates

- No destination available balance is required; no post-debit reconciliation
  or PaySim fraud label is consulted.
- Rule thresholds and high-amount limits are inherited from the application
  settings. Default scoring is not empirically calibrated to a loss budget.
- A debit exceeding the origin balance is a fraud-review signal here, not a
  replacement for the payment ledger's insufficient-funds enforcement.
- No ML artifact is loaded into v2. Train a **new** model using only v2
  pre-authorisation features and chronological, gapped evaluation before
  adding model inference.
- Add transaction idempotency and measured latency before any
  payment-authorisation pilot (authentication and atomic velocity ordering are in
  place).
- PaySim is synthetic; its fraud labels and balance artifacts limit
  generalisation. Do not report synthetic metrics as live fraud performance.
