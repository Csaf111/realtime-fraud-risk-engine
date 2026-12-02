# Threat model — fraud risk scoring service

Status: baseline review, 2026-11-08. This document describes the current `v1` API; it does **not** certify production readiness.

## Assets and trust boundaries

- **Payment decision integrity:** the score, decision, reasons, and threshold configuration must not be modified by untrusted clients.
- **Account and transaction privacy:** account identifiers, balances, transaction amounts, and velocity history are sensitive.
- **Model artifact integrity:** model JSON and feature schema are executable decision inputs even if they contain no code.
- **Service availability:** API, model loading, velocity store, and downstream decision consumers must tolerate malformed and repeated events.

```mermaid
flowchart LR
    U[Untrusted payment client] -->|TLS + authentication required in deployment| G[API gateway]
    G -->|validated request| A[FastAPI v1]
    A --> R[Rules + optional model]
    R <--> V[(Velocity state)]
    R --> O[Decision response]
    D[(PaySim / training data)] --> T[Offline training]
    T --> M[(Versioned model artifact)]
    M --> R
```

**Boundaries:** inbound HTTP is untrusted; a gateway is assumed but **not implemented by the application**. Velocity state and artifacts are privileged dependencies. Offline data is untrusted until validated. CI and deployment credentials are separate privileged boundaries.

## Abuse cases and controls

| Threat | Current posture | Required production control |
|---|---|---|
| Unauthenticated high-volume scoring or scraping | Optional built-in API keys on `/v1/*` (`FRE_API_KEYS`), checked before the body is read (`401`), failures in `fre_auth_failures_total`; no rate limiting; request bodies capped at `FRE_MAX_BODY_BYTES` before JSON parsing (`413`), batches at `FRE_MAX_BATCH_SIZE` | Gateway authentication, quotas, edge request-size limits and abuse monitoring |
| Transaction replay or duplicate events corrupt velocity counts | No durable idempotency contract | Authenticated idempotency key, bounded retention, deduplication and replay tests |
| Concurrent requests race on velocity state | Mitigated: snapshot and record are one atomic step (in-memory lock; Redis Lua script by default, or `WATCH`/`MULTI` with bounded retries), so a parallel burst can't share a stale count | Same-step events remain unordered and retries are not idempotent; partition by account and add idempotency keys |
| Post-authorisation information contaminates a decision | v1 rules/features reference post-transaction balances | Versioned pre-authorisation request contract, new feature schema and retraining; do not use v1 for payment authorisation |
| Label poisoning via `POST /v1/labels` (fake outcomes skew `fre_label_*` and the retraining feedback log) | Separate label scope (`FRE_LABEL_API_KEYS`): scoring keys cannot post labels and label keys cannot score | Issue label keys only to the case-management / chargeback job; review the feedback log before `train --feedback` |
| Malformed/poisoned training data | Data ingestion validation is being improved | Schema checks, finite-number checks, provenance, immutable datasets and reproducible splits |
| Compromised model artifact | Local artifact load; validation proposals exist | Digest/signature verification, trusted storage, review/approval and rollback |
| Sensitive data leaks into logs or metrics | Metrics should avoid high-cardinality account labels | Redaction tests, access controls, retention policies and no payload logging |
| Model drift and threshold instability | Baseline monitoring proposals exist | Reference-distribution checks, alert budgets, human review and safe rollback |
| Dependency or container compromise | CI and non-root Docker baseline exist | Lock dependencies, scan SBOM/images, least-privilege runtime, signed image provenance |
| Wrong environment promoted | CI/CD workflows exist; environment protection requires GitHub setup | Protected branches/environments, mandatory reviews, digest-pinned deploy and smoke tests |

## Deployment acceptance criteria

Before any production pilot: (1) eliminate post-event features, (2) implement authenticated ingress and rate limits, (3) enforce idempotency and per-account ordering, (4) verify artifact provenance, (5) perform temporal out-of-time evaluation with precision-recall and review-capacity metrics, (6) test failure modes and rollback, and (7) obtain privacy/security review.

## Verification exercises

- Submit invalid labels, non-finite monetary values, huge bodies, malformed JSON, and repeated transaction IDs; verify safe rejection and bounded resource use.
- Replay identical events across two workers and ensure velocity state is not double-counted.
- Submit transactions out of order and verify documented late-event policy.
- Simulate Redis/model unavailability and confirm fail-open/fail-closed behaviour is explicit, tested, and appropriate for the payment flow.
- Confirm no account identifiers or raw transaction payloads appear in Prometheus labels, access logs, traces, or exception messages.

This is a risk register and test plan, not evidence that the listed controls are already implemented.
