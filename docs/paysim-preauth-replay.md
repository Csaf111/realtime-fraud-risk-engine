# PaySim pre-authorisation replay

This tool replays PaySim rows in source order against the running `POST /v2/score`
endpoint. It is an integration/evaluation harness for the rules baseline, not a trained
model benchmark and not evidence that PaySim fields are equivalent to a live bank ledger.

## Decision-time boundary

The API payload is built from only:

- `step` (event-time ordering),
- `type`,
- `amount`,
- `nameOrig` and `nameDest` (HMAC-tokenised),
- `oldbalanceOrg`, mapped to `available_balance` as an explicitly documented dataset proxy.

The tool does **not** send `isFraud`, `isFlaggedFraud`, `newbalanceOrig`, or
`newbalanceDest`. The `isFraud` outcome is read only after the scoring response and is
used solely for offline evaluation. The replay fails closed if rows move backwards in
`step`, required columns are absent, numeric values are invalid, or transaction types are
unknown.

PaySim's `oldbalanceOrg` is a simulated pre-event balance. It is not a guarantee of
freshness, reservation semantics, or authoritative ledger availability in a real payment
system. Production integrations must obtain the balance from the payment platform's
authoritative ledger and define the consistency/freshness contract.

## Run

1. Install the project and development dependencies.
2. Start the API, for example: `uvicorn fraud_engine.api:app --host 127.0.0.1 --port 8000`.
3. Set a stable secret used only for pseudonymisation:

```bash
export FRE_REPLAY_HMAC_KEY="replace-with-a-stable-random-secret-of-at-least-32-characters"
export FRE_API_URL="http://127.0.0.1:8000"
# Set only when FRE_API_KEYS is configured on the API:
export FRE_API_KEY="your-scoring-key"
python scripts/replay_paysim_preauth.py /path/to/PS_20174392719_1491204439457_log.csv --limit 10000
```

Use the same HMAC key for comparable repeat runs. Never commit the key or raw PaySim
dataset. The API accepts the scoring key as a Bearer token. The output JSONL contains
pseudonymised transaction IDs and the delayed outcome label; protect it as evaluation data.

## Outputs and interpretation

- `artifacts/preauth-replay.jsonl`: one scored row per successful API response.
- `artifacts/preauth-replay-report.json`: overall decision counts, fraud prevalence, review rate,
  precision, recall and confusion matrix, plus the same metrics grouped independently by
  transaction type (`CASH_IN`, `CASH_OUT`, `DEBIT`, `PAYMENT`, `TRANSFER`), and the run
  manifest described below.

## Run manifest

Every report carries a `manifest` object recording exactly what the replay ran on, so a
result can be audited and reproduced later:

| Section | Fields |
|---|---|
| `dataset` | `file_name`, `sha256` and `size_bytes` of the **whole** input file (even with `--limit`), `rows_scored`, `first_step` / `last_step` of the scored rows (`null` when nothing was scored) |
| `replay` | `limit`, ordering rule, `scoring_endpoint` (path only; host is deliberately omitted), `api_key_used` (boolean only), pseudonymisation scheme, `random_seed` (`null`: the replay uses no randomness), `deterministic` |
| `service` | `rulebook_sha256` (SHA-256 of `GET /v2/rules` in canonical JSON), sorted `rule_codes`, and every `model_version` the API returned |
| `code` | git `revision` and whether tracked files were modified (`dirty`); both `null` outside a git checkout. `--code-revision <sha>` records a revision explicitly (e.g. from an exported CI tree) |

The rulebook is fetched **before** the first transaction is sent; if `/v2/rules` is
unreachable or malformed the replay fails without scoring anything, because results from an
unknown policy are not auditable.

The report deliberately contains no API host name, wall-clock timestamp, HMAC key, API key or
raw account identifier. Both the report-level and manifest-level `scoring_endpoint` fields
contain only `/v2/score`; the deployment URL is an execution parameter, not experiment identity. Two replays of the same file against a freshly started API with the
same rulebook and code revision therefore write byte-identical report files; diff
`manifest.service.rulebook_sha256` and `manifest.dataset.sha256` first when two reports
disagree. The manifest records evaluation provenance only: it does not make PaySim results
evidence of production payment performance.

Per-type metrics are important because transaction classes can have different fraud
prevalence and rule behaviour. Compare them alongside the overall metrics; small per-type
samples can produce unstable estimates, so retain each group's transaction count and avoid
ranking policies from tiny denominators.


Precision and recall are reported as JSON `null` when their denominator is zero (no flagged transactions for precision, or no fraud cases for recall). This means the metric is undefined for that sample, not zero performance. Empty samples therefore report both as `null`; retain transaction and confusion-matrix counts when interpreting results.

For the reported binary metrics, both `REVIEW` and `BLOCK` count as flagged; only
`APPROVE` counts as unflagged. This makes review workload explicit. Risk scores are
heuristic points, **not calibrated fraud probabilities**. Run on the same chronologically
ordered sample and fixed policy thresholds when comparing revisions.

The tool intentionally makes sequential requests because the v2 velocity state is
order-dependent. Reset the API's velocity and idempotency stores between independent
experiments; otherwise previous runs can affect later results. For full-dataset runs, use a
dedicated API instance and persistent/shared backends appropriate to the experiment.

## Dataset attribution

PaySim is a synthetic mobile-money dataset introduced in Lopez-Rojas, Elmir and Axelsson,
*PaySim: A Financial Mobile Money Simulator for Fraud Detection* (2016). Obtain it from the
original authors' distribution or the linked Kaggle mirror documented in the repository's
dataset guide. The dataset is not real customer data and results do not establish live
fraud performance.
