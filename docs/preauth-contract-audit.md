# Pre-authorisation contract: executable audit

`scripts/audit_preauth_contract.py` answers one question from the source code: does a scoring
path name a field that does not exist yet when a payment is authorised?

| Contract | Verdict | Role |
|---|---|---|
| **v2** (`/v2/score`, pre-authorisation) | passes | Release gate: runs in CI, any finding fails the build |
| **v1** (`/v1/score`, retrospective) | fails, by design | Informational: v1 reads post-transaction balances, so it is **not suitable for a live authorisation decision** |

The forbidden fields are `newbalanceOrig`, `newbalanceDest`, `isFraud` and `isFlaggedFraud`;
v2 also forbids `oldbalanceDest`, which belongs to another institution. A temporal
train/test split does not correct this kind of leakage.

## Run it

```bash
make audit-contract                                             # the v2 gate
python scripts/audit_preauth_contract.py                        # v1 report
python scripts/audit_preauth_contract.py --strict               # exits 1 on v1, as expected
pytest -q --no-cov tests/test_preauth_contract_audit.py
```

| Exit status | Meaning |
|---|---|
| 0 | Report written; with `--strict`, no findings |
| 1 | `--strict` and at least one finding |
| 2 | The audit could not run (no `/v2` route found, a missing module, an import it cannot follow). Never reported as a pass |

## What the v2 gate scans

It starts at every handler registered on a `/v2/*` route in `api.py`, including its request
schema, and follows names, imports and method calls through the package. All of `preauth.py`
and `preauth_rules.py` is scanned whether or not a route reaches it. So it finds:

- a rule that reads `txn.newbalanceOrig`, `txn["newbalanceOrig"]`, `txn.get(...)` or `getattr(...)`
- a forbidden field added to the request model
- a v1 balance helper borrowed by v2 code, or v2 traffic sent through the v1 engine

Each finding names the file, line, field and call path (`via`), and `scanned` lists every
definition covered, so a pass can be checked. The tests plant each of these leaks in a copy of
the package and require the gate to find it.

## Limitations

This is a static check on *names*. It does not catch a field name built at run time, a
forbidden value renamed before it reaches the API (a caller sending a post-debit balance as
`available_balance`), or time-travel errors inside a state store. Method calls are matched by
name because receivers are not typed, so it can scan more than actually runs, and a callable
stored and invoked under another name can escape it. It supplements the behavioural
tests (schema rejection, prior-only velocity, replay with flipped labels); it does not replace them.
