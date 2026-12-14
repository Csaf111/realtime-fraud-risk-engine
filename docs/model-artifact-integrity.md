# Model artifact integrity and trust boundary

The baseline is loaded from a local JSON artifact. It is **not** an authenticated or signed model registry: filesystem access and artifact provenance must be controlled by deployment infrastructure.

## Runtime validation

At model construction, the loader checks the exact ordered feature schema and vector lengths, then rejects NaN and positive/negative infinity in means, scales, coefficients and intercept. This prevents malformed artifacts from silently producing non-finite risk scores or decisions. Existing zero-variance scale handling remains compatible: finite nonpositive scales are normalised to 1.0, as in the original implementation.

Gradient-boosted tree artifacts (`model_type: "gradient_boosted_trees"`, see `fraud_engine/trees.py`) are checked tree by tree: equal-length node arrays, finite thresholds and leaf values, finite positive covers, split features inside the feature schema, child indices that point strictly forward (so no cycles or out-of-range jumps), child covers that sum to the parent's (required for TreeSHAP additivity), at least one tree and a maximum depth of 32 (bounding recursion and per-request latency). Unknown `model_type` values are rejected; artifacts without one are read as logistic baselines for backwards compatibility. Training additionally refuses to write a GBT artifact whose pure-Python predictions disagree with scikit-learn's.

Numerical range is checked at load too. A logistic artifact is rejected when any `coef / scale` or `mean / scale` overflows (a huge coefficient over a tiny positive scale would make every non-zero input contribute infinity). A tree artifact is rejected when `|base_score| + Σ max|leaf|` over its trees is not finite, which bounds the margin for **every** possible input, so `log_odds` and the expected value can never overflow.

At inference, the model rejects non-finite input feature values before standardisation, and the logistic model additionally fails closed (`ValueError`, never a NaN or infinite score) if a contribution or the summed log-odds still overflows; TreeSHAP contributions are checked the same way. The API independently validates incoming monetary values, and the shared feature code saturates overflowed intermediates (below), so schema-valid requests always reach the model with finite features.

## Bounded feature contract

Amounts and balances are validated as finite and non-negative, but IEEE-754 sums of two values near `sys.float_info.max` (about `1.8e308`) still overflow: `oldbalanceDest + amount` in `dest_balance_error`, `oldbalanceOrg + amount` for `CASH_IN`, and a velocity window holding a few near-max amounts. Before this was handled, one such request produced an infinite feature and the model path returned HTTP `500`; worse, the infinite window sum kept every later request from that account (or to that destination) failing until the window expired.

`fraud_engine.features.saturate` now clamps an infinite intermediate to `±float max` before the log transform, in `orig_balance_error`, `dest_balance_error` and the windowed amount sums (v1 and the v2 pre-authorisation features alike). Saturation is monotone, leaves every value that did not overflow bit-for-bit unchanged, and lives in the code shared by training and serving, so online/offline parity and the leakage guarantees are untouched. `tests/test_numeric_stress.py` sweeps every combination of `0`, `1` and `float max` across amount and balances for all five transaction types, plus overflowed velocity sums, and replays near-max requests through `/v1/score` (logistic and tree models) and `/v2/score`.

## Remaining risks

- JSON artifacts have no signature or provenance attestation. A SHA-256 pin can be enforced on the loaded bytes (`FRE_MODEL_SHA256`, see [Pinning the model artifact](../README.md#pinning-the-model-artifact-sha-256)), but it proves integrity, not who trained the model.
- The v1 scoring rules and feature pipeline still use post-transaction balances; **do not use v1 for live payment authorisation**.
- Model validation does not establish predictive accuracy, fairness, calibration or robustness to dataset shift.
- Numerical overflow is handled (bounded feature contract, load-time range checks, fail-closed inference), but a model whose weights are finite yet absurdly large can still saturate every score to `0` or `1`; that is a model-quality problem the promotion gate and shadow metrics have to catch, not a crash.

## Suggested deployment controls

Store versioned artifacts in an access-controlled registry, pin a verified SHA-256 digest in deployment configuration, review training provenance, run shadow scoring and canary checks, and define rollback thresholds. Never load untrusted artifacts from request input.
