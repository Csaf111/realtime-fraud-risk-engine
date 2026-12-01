# Decision-time contract

## Current boundary

The v1 API is a retrospective PaySim scoring demonstration. A chronological split and shared feature implementation do not make post-event fields available at authorisation. The following inventory is based on `features.py` and `rules.py` on v1.

| Input or feature | Availability | Migration decision |
|---|---|---|
| Amount, type, hour | Request time | Retain |
| Origin available balance | Conditional on authoritative ledger snapshot | Retain only with documented freshness |
| Merchant prefix | PaySim-specific proxy | Replace with trusted merchant classification |
| Origin/destination IDs | Request time | Use only as state keys |
| Prior velocity | Conditional on ordering and deduplication | Retain with explicit event ordering |
| orig_balance_error, dest_balance_error | Post-event balances | Remove |
| orig_drained, dest_zero_balances | Post-event balances | Remove |
| R002, R004, R005 | Post-event balances | Remove or redefine with new rule codes |

## Migration acceptance criteria

1. Version the request and feature schema; reject post-event balances and labels at the pre-authorisation boundary.
2. Use the same feature builder for replay and serving. Test invariance under changes to all post-event fields and labels; test same-step ordering assumptions.
3. Retrain artifacts against the new ordered feature contract; reject incompatible artifacts rather than silently reordering or filling missing inputs.
4. Compare rules and model on identical untouched future rows, with explicit train/validation/test windows and embargo. Report prevalence, average precision and realised alert rate/recall using thresholds fixed before test evaluation.
5. Record dataset digest, commit SHA, configuration, dependency versions and test results. Do not present synthetic smoke-test metrics as real-data performance.
6. Preserve authentication, idempotency, body limits and observability on the new endpoint. Do not promote it until integration and security checks pass.

## Trade-offs

Removing post-event features may reduce apparent PaySim accuracy. This is preferable to a high offline score based on unavailable inputs. PaySim is synthetic; even a valid temporal holdout does not establish generalisation to real payment traffic. Existing v1 artifacts remain retrospective only. See `dataset-paysim.md` for attribution and simulator caveats.

## Integration

Review existing PRs #8, #19, #26, #36 and #40 against the current v1 implementation before reusing their changes. Avoid merging stale branches wholesale or bypassing the staging-to-production approval gate. This document changes no runtime behavior and makes no new performance claims.
