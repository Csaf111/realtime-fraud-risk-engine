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
unknown. Cells are parsed with the [data-quality gate's field grammar](paysim-data-quality-gate.md#field-grammar-shared-with-the-replay)
(`fraud_engine.paysim_fields`), so the replay accepts exactly the `step`, money and `isFraud`
spellings the gate accepts: `+5`, ` 5`, `1_000` or non-ASCII digits fail both.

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

### Fixture benchmark (no server, no PaySim download)

```bash
make replay-fixture
# = FRE_REPLAY_HMAC_KEY=<fixture key> python scripts/replay_paysim_preauth.py --in-process \
#     --output artifacts/fixture-replay.jsonl --report artifacts/fixture-replay-report.json
```

`--in-process` scores against a freshly built `create_app(Settings())` through Starlette's
test client instead of an HTTP endpoint. It is still the real application: the strict
`/v2/score` schema, the P-rules, the v2 velocity namespace and idempotency all run exactly
as served. The instance uses default settings (never the `FRE_*` environment), empty
in-memory velocity and idempotency stores that die with the run, and no API keys, so no
earlier experiment can leak into the result. Without a CSV argument it replays the
committed fixture `tests/fixtures/paysim_preauth_fixture.csv`.
The manifest's `replay.transport` records which path ran (`http`, or the in-process
description), and in-process reports carry no host at all: `scoring_endpoint` is
`/v2/score`.

The fixture is **hand-built synthetic data in the PaySim column layout, not PaySim rows**
(26 transactions over steps 1–6, safe to redistribute). It is shaped to reach every outcome
the report distinguishes: all five transaction types, `APPROVE` / `REVIEW` / `BLOCK`, every
confusion-matrix cell, origin-velocity (P005) and destination fan-in (P006) rules, and
transaction types with no fraud or no flags (their precision / recall stay `null`). Its
counts are far too small to say anything about fraud performance; it exists to make the
pipeline reproducible and regression-tested.

CI pins the outcome: `tests/test_replay_fixture.py` replays the fixture and compares the
rendered report byte-for-byte with `tests/fixtures/paysim_preauth_fixture.report.json`
(whose `manifest.code` is `null`; the CLI records the checkout's revision there, which is the
only difference). The same tests check that two fresh runs write identical reports and
events, that only the seven decision-time fields reach the endpoint, that redelivering the
whole fixture returns every original result as an idempotent replay without recording
velocity again, and that a reused `transaction_id` with a different payload fails the run
with `409`. After an intentional rule or fixture change, regenerate the golden with
`FRE_UPDATE_GOLDEN=1 pytest tests/test_replay_fixture.py` and review the diff in the PR.
`.gitattributes` keeps fixture bytes exact on every platform, because the manifest records
their SHA-256.

The report does not depend on the HMAC key (only pseudonymised identifiers would, and they
are not reported), so the fixed fixture key in the Makefile is not a secret; use a real
secret for PaySim runs.

## Scoring response contract

The replay accepts a scoring response only when it is a JSON object with a recognised
decision (`APPROVE`, `REVIEW`, or `BLOCK`), a finite numeric `risk_score` in the inclusive
range 0–1, and a non-empty `model_version`. A malformed response aborts the replay instead
of being counted as a valid decision or silently biasing evaluation metrics. Boolean values
are not accepted as numeric scores.

## Transport failures and retries

The replay sends one transaction at a time and treats delivery as at-least-once. Failure
semantics are explicit:

| Failure | Behaviour |
|---|---|
| `429`, `502`, `503` (including a concurrent duplicate still in flight), `504` | Retried |
| Connection refused / reset, DNS failure, connect or read timeout (`--timeout`, default 15 s) | Retried |
| Any other status (`400`, `401`, `403`, `409`, `413`, `422`, `500`, ...) | Fails the run at once |
| A `200` whose body is not a valid scoring response | Fails the run at once |
| `GET /v2/rules` unreachable or malformed | Fails the run before anything is scored |

A retry resends the **identical** payload with the same `transaction_id`. That is the
only safe resend: a timeout or reset can hide a request the API already committed, and the
API's idempotency then returns the original decision (`X-Idempotent-Replay: true`) without
recording velocity a second time. Retries are bounded by `--max-attempts` (default 3, i.e.
up to two retries; `1` disables them) with exponential backoff starting at
`--retry-backoff` seconds (default 0.5: 0.5 s, 1 s, ...). When the attempts run out the
replay **fails closed**: it exits non-zero and publishes neither a report nor an event log
(see [all-or-nothing outputs](#all-or-nothing-outputs)). It never skips a row,
because a gap would silently change both the order-dependent velocity history of every
later transaction and the evaluated sample.

The policy is recorded in `manifest.replay.retry`. How many retries a run needed is printed
to stderr, not written to the report: retries never change a decision, so the report stays
a function of the inputs and two runs still compare byte-for-byte. `tests/test_replay_retry.py`
pins this through the real `/v2` app: responses lost *after* the app committed them (including
rows inside the P005 burst and P006 fan-in windows) are retried and the report and events are
byte-identical to the golden; outages longer than the policy and `409` conflicts fail the run.

## All-or-nothing outputs

A replay either publishes a complete event log *and* its report, or changes nothing on disk.
While it runs, events are written to a hidden staging file beside `--output`
(`.<name>.<pid>.partial`); the report is staged beside `--report` once every row has been
scored. Both are then renamed into place with `os.replace` (atomic on one filesystem), the
event log first and the report last, so a new report always sits beside the event log it
describes. Any failure (an exhausted retry, a `409`, an invalid response or row, a rule
outside the pinned rulebook, Ctrl-C) deletes the staging files and exits non-zero, leaving
the previous run's files exactly as they were: a failed rerun can neither truncate a good
report nor leave a half-written event log that disagrees with it. Before this, the event log
was opened in place, so a failure on row 10 replaced the last good log with nine rows.

Paths that would clobber each other fail before the rulebook is fetched or anything is
scored: `--output` or `--report` resolving to the input dataset (which the rename would
overwrite), or `--output` and `--report` resolving to one file. Staging files are created
exclusively, so an unexplained leftover one (from a `SIGKILL`) is never silently reused.
`tests/test_replay_outputs.py` pins this through the real `/v2` app and the CLI.

## Outputs and interpretation

- `artifacts/preauth-replay.jsonl`: one scored row per successful API response, including the
  `rule_codes` that fired (in response order).
- `artifacts/preauth-replay-report.json`: overall decision counts, fraud prevalence, review rate,
  precision, recall and confusion matrix, plus the same metrics grouped independently by
  transaction type (`CASH_IN`, `CASH_OUT`, `DEBIT`, `PAYMENT`, `TRANSFER`), average precision
  overall and per type, value-weighted outcomes overall and per type, [decision-tier
  outcomes](#decision-tiers), [per-rule attribution](#rule-attribution), [time-slice
  stability](#time-slice-stability), [operating points](#operating-points), the baseline
  comparison and the run manifest described below.
- Every block with counts and rates (overall, each transaction type, and the baseline) also has
  `confidence_95`: 95% Wilson score intervals `[lower, upper]` for `fraud_prevalence`,
  `review_rate`, `precision` and `recall`, each `null` exactly when its rate is. On the
  fixture, v2 precision 0.750 (3/4) has the interval `[0.301, 0.954]` and the baseline's
  0.667 (2/3) has `[0.208, 0.939]`: almost the same range, which is the honest reading of
  26 rows. The intervals assume independent rows and a fixed denominator, so on real data
  with repeat accounts they understate the uncertainty
  ([README](../README.md#confidence-intervals)).

## Baseline comparison

`baseline_comparison` answers "would one obvious rule have done as well?". The baseline
(`fraud_engine.baseline`) flags every payment with `amount >= 200000` and nothing else. It
uses only the amount already sent to `/v2/score`, so it respects the same decision-time
boundary, and it runs on exactly the same payments.

The threshold equals the default P002 setting and is fixed before the run. Override it with
`--baseline-amount`, but choose the value before looking at results: picking the one that
scores best on the evaluated sample would fit the baseline to its own test data. The value
used is recorded in the report.

| Field | Meaning |
|---|---|
| `baseline` | The rule and threshold, then the same counts and rates the policy gets |
| `average_precision` | Threshold-free ranking quality: v2 ranked by `risk_score`, the baseline by `amount`. Tied scores form one group, so row order cannot change it |
| `agreement.fraud`, `agreement.legitimate` | How many payments both, only v2, only the baseline, or neither flagged |

On the committed fixture (6 frauds, 20 legitimate payments):

| | v2 rules | Amount ≥ 200,000 |
|---|---|---|
| Flagged | 4/26 | 3/26 |
| Precision | 0.750 (3/4) | 0.667 (2/3) |
| Recall | 0.500 (3/6) | 0.333 (2/6) |
| Average precision | 0.602 | 0.443 |
| Fraud only this policy flagged | 1 | 0 |
| Legitimate payments only this policy flagged | 1 | 1 |

Both policies miss the other 3 frauds. The fixture deliberately contains a small-value fraud
that only balance and velocity rules can see, so v2 coming out ahead here is by construction:
it shows that the comparison works, not that v2 is better. A meaningful comparison needs a
full PaySim run, and even that measures simulated fraud only.

The two policies flag different numbers of payments, so never read recall without the
flagged count. Average precision is `null` for any group without fraud, and v2 scores take
few distinct values, so large tied groups are normal.

## Value-weighted outcomes

Counting payments treats a 55 fraud and a 210,000 fraud as equal. A fraud team also needs
the money: how much stolen value a policy stops, and how much legitimate value it holds up
for review or blocks (the customer-friction cost). The report's `value` object
(`fraud_engine.evaluation.value_report`) gives both, overall, for each transaction type and,
under `baseline_comparison.baseline.value`, for the amount baseline on the same payments.

| Field | Meaning |
|---|---|
| `fraud_count`, `fraud_flagged_count` | Fraud payments, and how many of them were flagged |
| `fraud_value`, `fraud_value_flagged`, `fraud_value_missed` | Their summed `amount`, split by whether the payment was flagged |
| `value_recall` | `fraud_value_flagged / fraud_value`; `null` when there is no fraud value |
| `legitimate_count`, `legitimate_flagged_count` | Legitimate payments, and how many were flagged |
| `legitimate_value`, `legitimate_value_flagged` | Their summed `amount`, and the part held up |
| `legitimate_value_flag_rate` | `legitimate_value_flagged / legitimate_value`; `null` when there is no legitimate value |

Sums use exact decimal arithmetic on the amounts as written (`0.1 + 0.2` is `0.3`, not
`0.30000000000000004`), so the figures do not depend on row order. Amounts are in PaySim's
own currency units. Like every other metric here, the labels are read only after scoring
and the amounts are the ones already sent to `/v2/score`, so nothing crosses the
decision-time boundary. Flagged value is value at stake, not money recovered: a `REVIEW`
can still be approved by an analyst, and PaySim says nothing about chargebacks or recovery.

On the committed fixture:

| | v2 rules | Amount ≥ 200,000 |
|---|---|---|
| Fraud value flagged | 99.63% (416,025 / 417,580) | 99.38% (415,000 / 417,580) |
| Fraud value missed | 1,555 | 2,580 |
| Legitimate value flagged | 1.14% (3,000 / 263,523.59) | 94.87% (250,000 / 263,523.59) |

Both policies stop almost all fraud value because the two largest frauds exceed 200,000; v2
catches half the frauds by count (3/6) yet 99.6% of the value. The baseline's one false
alarm is the largest legitimate payment, so by value it holds up almost everything
legitimate, which payment counts (1/20 for each policy) hide. As with the counts, this is
what the hand-built fixture was shaped to show, not a performance claim.

## Decision tiers

Every metric above counts `REVIEW` and `BLOCK` alike as "flagged" (so the report's
`review_rate` is really the flag rate). For a fraud team they are different costs: a
`BLOCK` declines the customer at once, a `REVIEW` puts the payment in an analyst queue.
`by_decision` (`fraud_engine.evaluation.decision_tier_report`) reports each tier on its own:

| Field | Meaning |
|---|---|
| `payments`, `share` | Payments given this decision, and their share of all payments (for `BLOCK`, the hard-decline rate) |
| `fraud_count`, `legitimate_count` | Fraud and legitimate payments in the tier |
| `fraud_rate` | `fraud_count / payments`: the tier's precision for `REVIEW` and `BLOCK`, the share of approvals that were fraud (false omission rate) for `APPROVE`; `null` for an unused tier |
| `fraud_value`, `legitimate_value` | Summed `amount` of each, exact decimal sums as in `value` |
| `confidence_95` | Wilson intervals for `share` and `fraud_rate`, `null` exactly when the rate is |

All three tiers are always present, so a run that never blocks still shows `BLOCK` with
`payments: 0`. `REVIEW` plus `BLOCK` reconciles exactly with the confusion matrix and the
`value` object (a test checks this). On the committed fixture:

| Tier | Payments | Fraud in tier | Fraud value | Legitimate value |
|---|---|---|---|---|
| `BLOCK` | 1 (3.85%) | 1/1 | 1,025 | 0 |
| `REVIEW` | 3 (11.54%) | 2/3 | 415,000 | 3,000 |
| `APPROVE` | 22 (84.62%) | 3/22 | 1,555 | 260,523.59 |

The single block is a 1,025 fraud caught by the balance and velocity rules (P003, P004,
P006); the two high-value frauds land in review, so on this fixture analysts, not the hard
decline, stand between the policy and almost all the fraud value. With 1 blocked payment the `BLOCK` precision interval is
`[0.207, 1.0]`: the tier is exercised, not measured.

## Rule attribution

Fraud-operations teams tune a rules engine one rule at a time, so the report also asks of
each rule: how often does it fire, how much of what it fires on is fraud, how much of all
the fraud does it touch, and does it fire mostly on payments that are approved anyway?
`by_rule` (`fraud_engine.evaluation.rule_attribution_report`) answers that per rule code,
in the order of the rulebook pinned in the manifest, from the `rule_hits` in each
`/v2/score` response:

| Field | Meaning |
|---|---|
| `fired`, `fire_rate` | Payments the rule fired on, and their share of all payments |
| `fraud_count`, `legitimate_count`, `fraud_rate` | Fraud and legitimate payments among its firings; `fraud_rate` is the rule's hit precision, `null` if it never fired |
| `fraud_coverage` | Share of *all* fraud payments the rule fired on; `null` when there was no fraud |
| `fraud_value`, `legitimate_value`, `fraud_value_coverage` | Summed `amount` of its firings, and their share of all fraud value (exact decimal sums as in `value`) |
| `by_decision` | How many of its firings ended in `APPROVE`, `REVIEW` and `BLOCK` |
| `confidence_95` | Wilson intervals for `fire_rate`, `fraud_rate` and `fraud_coverage`, `null` exactly when the rate is |

Every rulebook rule is listed even if it never fired. The replay fails closed, with no
report, if a response has a missing or malformed `rule_hits` list, names a rule twice, or
fires a rule the pinned rulebook does not list (the served policy changed mid-run), and if
the rulebook itself repeats a code. Rules add points, so firing is association, not cause:
a rule present on a blocked payment did not necessarily decide it. On the committed
fixture (`make replay-fixture`):

| Rule | Fired | Fraud among firings | Fraud covered | Fraud value covered | APPROVE / REVIEW / BLOCK |
|---|---|---|---|---|---|
| P001 high-risk type | 16 (61.54%) | 0.312 (5/16; 95% CI 0.142–0.556) | 5/6 | 99.99% | 12 / 3 / 1 |
| P002 high amount | 3 (11.54%) | 0.667 (2/3; 95% CI 0.208–0.939) | 2/6 | 99.38% | 1 / 2 / 0 |
| P003 debit > balance | 2 (7.69%) | 0.500 (1/2; 95% CI 0.095–0.905) | 1/6 | 0.25% | 0 / 1 / 1 |
| P004 ≥95% of balance | 5 (19.23%) | 0.600 (3/5; 95% CI 0.231–0.882) | 3/6 | 99.63% | 1 / 3 / 1 |
| P005 origin velocity | 1 (3.85%) | 1.000 (1/1; 95% CI 0.207–1.000) | 1/6 | 0.12% | 1 / 0 / 0 |
| P006 destination velocity | 1 (3.85%) | 1.000 (1/1; 95% CI 0.207–1.000) | 1/6 | 0.25% | 0 / 0 / 1 |

P001 is the broadest rule (it fires on every TRANSFER / CASH_OUT) and 12 of its 16 firings
end in APPROVE: on its own 15 points it only raises scores. P005's only firing is a fraud
that is still approved (the fourth burst cash-out reaches 0.25), which is the kind of miss
this view exists to surface. With 1 to 16 firings per rule, the intervals span most of
`[0, 1]`: the fixture exercises every rule, it does not rank them.

## Time-slice stability

One precision or recall over a whole replay can hide a policy that works early in the sample
and fails later: a fraud pattern that only appears mid-month, or velocity rules whose state is
still warming up. `by_time_slice` (`fraud_engine.evaluation.time_slice_report`) splits the
scored rows into consecutive windows of `--slice-steps` steps (default 24, one simulated day:
a PaySim step is one hour), aligned to the first replayed step, and reports each window with
the overall contract: counts, rates and Wilson intervals (`outcome_report`) plus
value-weighted outcomes (`value`).

| Field | Meaning |
|---|---|
| `slice_steps`, `alignment` | Window width, and that window `k` covers steps `first + k·slice_steps` to `first + (k+1)·slice_steps − 1` |
| `slices[]` | `first_step`, `last_step`, then the same fields as the overall report (`transactions`, `fraud_prevalence`, `review_rate`, `precision`, `recall`, `confusion`, `confidence_95`) and `value` |
| `stability.slices`, `empty_slices`, `slices_without_fraud` | How many windows, how many had no payments, how many had payments but no fraud |
| `stability.precision` / `recall` / `review_rate` | Lowest and highest **defined** value across windows, the `first_step` of each, their `range`, and `slices_defined` |

Every window between the first and last step is listed, empty ones included (rates `null`), so
a gap in the data shows up instead of being skipped. A window with no fraud has no recall and
is left out of the recall spread rather than counted as 0. The windows partition the run: their
confusion cells and value sums add up to the overall ones. `step` is only used to group rows
that were already scored; the width is recorded as `manifest.replay.slice_steps` and checked
before the first request, so a bad value never costs a replay.

The committed fixture spans steps 1–6, inside one day, so `make replay-fixture` reports a single
window equal to the overall result. Narrow windows show what the section is for
(`FRE_REPLAY_HMAC_KEY=fixture-only-pseudonymisation-key-not-a-secret python
scripts/replay_paysim_preauth.py --in-process --slice-steps 3`):

| Steps | Payments | Fraud | Flagged | Precision | Recall | Fraud value flagged |
|---|---|---|---|---|---|---|
| 1–3 | 16 | 4 | 3 | 1.000 (3/3; 95% CI 0.439–1.000) | 0.750 (3/4; 95% CI 0.301–0.954) | 99.76% |
| 4–6 | 10 | 2 | 1 | 0.000 (0/1; 95% CI 0.000–0.793) | 0.000 (0/2; 95% CI 0.000–0.658) | 0.00% |

The overall precision of 0.750 and recall of 0.500 are an average of a window where v2 catches
three of four frauds with no false alarm and a window where it catches neither fraud and its
one alert is wrong. On 10 to 16 payments the intervals overlap, so this is a demonstration of
the view, not evidence of drift; on the full dataset, read windows through their intervals and
counts, never their point estimates alone.

## Operating points

The served policy flags a payment when its `risk_score` reaches `FRE_REVIEW_THRESHOLD`; that is
one point on a curve. Sizing an analyst queue needs the rest of it: raise the threshold and how
much review load goes, and how much fraud (by count and by value) stops being caught?
`operating_points` (`fraud_engine.evaluation.operating_point_report`) answers from the scores the
replay already received, without re-scoring anything or touching the API's configuration.

| Field | Meaning |
|---|---|
| `rule` | `flag when risk_score >= threshold` |
| `points[]` | One per distinct observed score, highest first: `threshold`, `payments_at_threshold` (payments scoring exactly that), then the overall report's fields for "flag if score ≥ threshold" (`flagged_count`, `review_rate`, `precision`, `recall`, `confusion`, `confidence_95`) and `value` |
| `points[].served_policy` | `true` on the one cut-off that flags exactly the payments the served policy flagged |
| `served_policy_threshold`, `thresholds` | That cut-off's threshold (`null` if none reproduces the served decisions, e.g. nothing was flagged), and how many points there are |

Each point flags a strict superset of the one above it, and ties are never split: a threshold
cannot separate payments with the same score, so the curve only has points a policy could
actually run at. The points are counted in one sorted pass, so the cost grows with the rows,
not rows × thresholds; the v2 score is a capped sum of six fixed rule points, so there are at
most 64 distinct values. Scores are heuristic queue priorities: a cut-off's precision
is what it was on these rows, not a calibrated fraud probability, and choosing a threshold
from the same rows you report it on overfits them. On the full dataset, pick the threshold on
an earlier window and read its outcome on a later one.

On the committed fixture (`make replay-fixture`), eight cut-offs:

| Threshold | Flagged (review rate) | Precision | Recall | Fraud value flagged | Legitimate value flagged |
|---|---|---|---|---|---|
| 0.80 (served BLOCK) | 1 (3.85%) | 1.000 (1/1; 95% CI 0.207–1.000) | 0.167 (1/6; 95% CI 0.030–0.564) | 0.25% (1,025) | 0.00% (0) |
| 0.65 | 2 (7.69%) | 0.500 (1/2; 95% CI 0.095–0.905) | 0.167 (1/6; 95% CI 0.030–0.564) | 0.25% (1,025) | 1.14% (3,000) |
| **0.50 (served REVIEW)** | 4 (15.38%) | 0.750 (3/4; 95% CI 0.301–0.954) | 0.500 (3/6; 95% CI 0.188–0.812) | 99.63% (416,025) | 1.14% (3,000) |
| 0.35 | 5 (19.23%) | 0.600 (3/5; 95% CI 0.231–0.882) | 0.500 (3/6; 95% CI 0.188–0.812) | 99.63% (416,025) | 2.05% (5,400) |
| 0.30 | 6 (23.08%) | 0.500 (3/6; 95% CI 0.188–0.812) | 0.500 (3/6; 95% CI 0.188–0.812) | 99.63% (416,025) | 96.92% (255,400) |
| 0.25 | 7 (26.92%) | 0.571 (4/7; 95% CI 0.250–0.842) | 0.667 (4/6; 95% CI 0.300–0.903) | 99.75% (416,525) | 96.92% (255,400) |
| 0.15 | 16 (61.54%) | 0.312 (5/16; 95% CI 0.142–0.556) | 0.833 (5/6; 95% CI 0.436–0.970) | 99.99% (417,525) | 99.16% (261,300) |
| 0.00 | 26 (100.00%) | 0.231 (6/26; 95% CI 0.110–0.421) | 1.000 (6/6; 95% CI 0.610–1.000) | 100.00% (417,580) | 100.00% (263,523.59) |

The 0.50 row is the headline result and the 0.80 row is the BLOCK tier, as they must be
(`tests/test_operating_points.py` checks both against the golden report). Lowering the
threshold to 0.25 would catch a fourth fraud for three more alerts, but one of them is the
250,000 legitimate payment, so legitimate value held up jumps from 1.1% to 96.9%: the count
view and the value view of the same cut-off disagree. On 26 rows every interval overlaps its
neighbours, so this shows the view, not a threshold recommendation.

## Run manifest

Every report carries a `manifest` object recording exactly what the replay ran on, so a
result can be audited and reproduced later:

| Section | Fields |
|---|---|
| `dataset` | `file_name`, `sha256` and `size_bytes` of the **whole** input file (even with `--limit`), `rows_scored`, `first_step` / `last_step` of the scored rows (`null` when nothing was scored) |
| `replay` | `limit`, ordering rule, `transport`, `retry` policy (see above), `slice_steps` ([time-slice stability](#time-slice-stability)), `scoring_endpoint` (path only; host is deliberately omitted), `api_key_used` (boolean only), pseudonymisation scheme, `random_seed` (`null`: the replay uses no randomness), `deterministic` |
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


Precision and recall are reported as JSON `null` when their denominator is zero (no flagged transactions for precision, or no fraud cases for recall). This means the metric is undefined for that sample, not zero performance. Empty samples therefore report both as `null`, along with prevalence and review rate; retain transaction and confusion-matrix counts when interpreting results.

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
