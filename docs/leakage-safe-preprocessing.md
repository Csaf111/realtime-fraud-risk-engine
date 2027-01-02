# Leakage-safe preprocessing plan

Fraud models are easy to over-score offline and disappointing in production. Almost always
the cause is leakage: the model saw information at training time that it won't have at
decision time. This plan lists every leakage route that applies to PaySim and the control
that blocks it. Each control is enforced in code and covered by a test.

## Principles

1. **Point-in-time correctness.** A feature for a transaction at time *t* may only use the
   transaction payload and events strictly before it.
2. **One feature implementation.** Training and serving call the same
   `compute_features()` and `VelocityStore`. Nothing is re-implemented in pandas.
3. **Split by time, never at random.** Test data is always in the future relative to
   training data, with a gap.
4. **Fit on train only.** Every fitted statistic (scaler mean/std, thresholds, encoders)
   comes from training rows.
5. **Fail loudly.** `leakage_checks()` raises `LeakageError` and stops training.

## Leakage routes and controls

| # | Route | Why it leaks | Control | Test |
|---|---|---|---|---|
| L1 | `isFraud` used as a feature | It's the answer | Excluded from `FEATURE_NAMES`. API schema is `extra="forbid"`, so posting it gives 422 | `test_leakage_checks_reject_forbidden_features`, `test_label_columns_rejected` |
| L2 | `isFlaggedFraud` used as a feature | Output of another decision system, correlated with the label and unavailable at authorisation | Dropped in `build_feature_frame` (`LEAKY_COLUMNS`) | `test_feature_frame_excludes_leaky_columns` |
| L3 | Random row split | Neighbouring rows from the same hour or the same mule end up in both train and test, so the model learns the period instead of the pattern | `temporal_split()` by `step` | `test_temporal_split_has_gap` |
| L4 | No gap between train and test | Labels arrive late in reality (chargebacks take days), and late-train behaviour bleeds into early-test | `gap_steps` (default 24h) dropped between partitions | `test_temporal_split_has_gap`, `leakage_checks` overlap rule |
| L5 | Velocity features using future rows | Rolling or group stats computed over the whole frame look ahead | Stream replay: `snapshot()` before `record()` | `test_future_rows_do_not_change_past_features`, `test_snapshot_excludes_current_event` |
| L6 | Self-inclusion in aggregates | A transaction counts itself in its own velocity | The snapshot is read before the event is recorded (`snapshot_and_record`) | `test_snapshot_excludes_current_event` |
| L7 | Label-aware features (target encoding, "past fraud count for this mule") | Uses labels that wouldn't be known yet | No feature reads `isFraud`. Building features with every label flipped gives identical output | `test_features_do_not_depend_on_labels` |
| L8 | Scaler fitted on all data | Test distribution leaks into train | `fit_standardiser(train)` only | `test_standardiser_uses_train_only` |
| L9 | Raw IDs as features | `nameOrig`/`nameDest` memorise specific accounts and don't generalise | IDs are only velocity keys, never values. `leakage_checks` rejects them | `test_leakage_checks_reject_forbidden_features` |
| L10 | `step` as a raw feature | Lets the model learn "fraud happened late in the month" | Only cyclic hour-of-day (`hour_sin/cos`) is used | `test_leakage_checks_reject_forbidden_features` |
| L11 | Train/serve skew | Offline pandas features differ subtly from online code | Shared code path. Parity test replays rows online and compares | `test_offline_features_match_online` |
| L12 | Single-class partition | Metrics silently become undefined or misleading | `leakage_checks` asserts both classes in train and test | `test_leakage_checks_reject_single_class` |
| L13 | Drift baseline built from labels or the test window | A reference tuned on the evaluation period hides real drift and quietly reuses held-out data | `ScoreReference` is built from served scores on the train-window tail only; labels are never read | `test_reference_is_label_independent`, `test_train_writes_reference_from_training_window_only` |
| L14 | Feature drift reference that reads labels, IDs or the test window, or bins features differently online | A skewed baseline masks or fakes input drift; binning drift between train and serve breaks parity | `FeatureReference` is built only from the served `FEATURE_NAMES` columns on the train-window tail; its feature set must equal `FEATURE_NAMES` exactly and the same `value_bin` code bins online values | `test_feature_reference_is_label_independent`, `test_train_writes_feature_reference_from_training_window_only`, `test_reference_rejects_feature_mismatch_and_empty` |
| L15 | Delayed labels fed back into serving | Once labels flow into the running service, it is tempting to use them ("this account had fraud before"), which leaks future outcomes into scores and breaks offline/online parity | `POST /v1/labels` writes only to `OutcomeTracker` (score, decision, label counts). Features, rules, model and `VelocityStore` never see it; labels join only to decisions this replica actually served | `test_labels_do_not_change_later_scores`, `test_what_if_batch_scores_are_not_tracked` |
| L16 | Feedback-log retraining set rebuilt or mis-aligned | Re-deriving features for labelled traffic later uses state that didn't exist at decision time; a log from a different feature set silently re-ordered into the model's inputs breaks parity; using the old score/decision/ids as inputs teaches the model to copy itself | `FRE_FEEDBACK_LOG_PATH` records the served, point-in-time feature dict captured before the label; `read_feedback` rejects any line whose features differ from `FEATURE_NAMES`; `feedback_dataset` emits only `FEATURE_NAMES` columns in `X` (ids, `step`, score, decision stay metadata) | `test_api_feedback_loop_matches_served_features`, `test_from_json_rejects_contract_violations`, `test_dataset_is_time_ordered_deduped_and_excludes_metadata` |
| L17 | Retraining on feedback without a time split, or on the live score | A random split lets the candidate train on labels from after its test window; using the logged `risk_score` as an input teaches the candidate to copy the live model | `train --feedback` reuses `temporal_split` (embargo gap) and `leakage_checks`; the logged score is kept only as the `served_baseline` metric; the artifact's `feature_names` equal `FEATURE_NAMES` | `test_retrain_from_feedback_end_to_end`, `test_single_class_feedback_fails_leakage_checks`, `test_feedback_frame_is_deduped_time_ordered_and_drops_ids` |
| L18 | Promotion decided on data a model was trained on | Grading a feedback-retrained candidate on rows inside its training window (or embargo) flatters it and promotes overfit models; letting labels or the logged score reach either model turns the comparison into a label leak | `fraud_engine.promote` scores only the served `FEATURE_NAMES` vectors; its window starts after the later of both models' `cutoff_step + gap_steps` (from artifact metadata) and an earlier `--after-step` raises `LeakageError`; too few labelled frauds is refused, not passed | `test_window_overlapping_training_data_is_a_leakage_error`, `test_labels_never_change_scores`, `test_thin_evidence_is_refused_not_passed` |
| L19 | Client retries recorded as new events | A retried request is scored again and recorded in velocity a second time, so online velocity counts events the offline replay (one row = one event) never sees; the retry can also get a different decision than the original | `IdempotencyCache`: a repeated `transaction_id` with the same payload replays the stored result without touching velocity, metrics or labels; a different payload under the same id is rejected (`409`). The id is a dedup key only, never a feature. The streaming consumer applies the same store to at-least-once redeliveries (replay, or dead letter `conflict`) | `test_retry_replays_without_recording_velocity`, `test_same_id_different_payload_is_409`, `test_batch_with_conflicting_ids_is_rejected_before_scoring`, `test_redelivery_replays_without_recording_velocity` |
| L20 | v2 code quietly reading a post-event field | The request schema rejects these fields, but a later change could widen the schema, borrow a v1 balance helper or score v2 with the v1 engine, and pre-authorisation decisions would then depend on data that does not exist yet | `make audit-contract` (CI step) follows every call from the `/v2/*` handlers and fails on any named post-event field or label, reporting the call path | `test_v2_request_path_never_names_a_post_event_field`, `test_planted_v2_leak_is_found` |
| L21 | Evaluation-only raw columns used as features | The feature frame carries raw `amount` and `type` so the training report can weight outcomes by value and split them by type; feeding either straight to the model would bypass the served feature definitions (`log_amount`, `type_*`) and break online/offline parity | Copied in after features are computed (`EVAL_COLUMNS`), read only after scoring; `leakage_checks` rejects them as feature columns | `test_leakage_checks_refuse_evaluation_columns_as_features`, `test_features_do_not_depend_on_the_evaluation_columns` |

## Known risks that remain (be honest about them)

- **Post-transaction balances.** `newbalanceOrig` / `newbalanceDest` describe the state
  *after* the transaction. In a real authorisation flow you'd know the *proposed* new
  balance. You might not know the destination's post-balance (it lives at another
  institution). The engine keeps these features because PaySim provides them and the API
  receives them in the payload. Before production use, confirm each one is actually
  available at decision time, and drop it if not. The `dest_balance_error` and
  `dest_zero_balances` features are the main suspects.
- **Simulator artefacts.** The balance inconsistencies in PaySim are unusually predictive
  of fraud (see `dataset-paysim.md`). High offline scores mostly measure how well the model
  learned the simulator. Report results with that caveat, and compare against the
  rules-only baseline that `train.py` always reports.
- **Within-step ordering.** PaySim gives hour-level timestamps. Rows inside the same step
  are replayed in file order, which is assumed to be event order.
- **Per-process state.** The in-memory `VelocityStore` is per replica. With several
  replicas, set `FRE_VELOCITY_BACKEND=redis`: `RedisVelocityStore` applies the same
  `(step - window, step]` filter and is parity-tested against the in-memory store, so
  offline (training replay, always in-memory) and online features stay identical.
  Serving and offline replay both call `snapshot_and_record`, which reads the window and
  records the event atomically (lock in memory; one Lua script call, or `WATCH`/`MULTI`, in Redis), so concurrent
  requests for the same account are serialised and each sees every event committed before
  it. Requests in the same step have no defined order between them; partition by account
  if strict ordering matters.

## Pipeline order (what `fraud_engine.train` does)

```
load_paysim ── validate_schema
     │
build_feature_frame        (drop isFlaggedFraud → sort by step → stream replay)
     │
temporal_split             (train ≤ cutoff | gap dropped | test > cutoff+gap)
     │
leakage_checks             (raise on any violation)
     │
fit_standardiser(train)    → LogisticRegression(class_weight="balanced")
     │
evaluate on test           (model vs rules-only: ROC-AUC, PR-AUC, precision, recall)
     │
[optional] alert budget    (thresholds from score quantiles on the train-window tail,
     │                      label-free; then alert rate/precision/recall on test)
score reference            (binned served scores on the same train-window tail,
     │                      label-free, never the test window → drift PSI baseline)
feature reference          (per-feature decile bins on the same tail, served
     │                      FEATURE_NAMES only → per-feature PSI baseline)
models/baseline.json + baseline.metrics.json + baseline.score_reference.json
                     + baseline.feature_reference.json
```

## Evaluation guidance

- Lead with **PR-AUC**. ROC-AUC looks flattering at 0.1% prevalence.
- Choose operating thresholds from an **alert budget** (e.g. "review at most 0.5% of
  traffic"), then report recall at that budget.
- When tuning thresholds, use a validation window *between* train and test. Never tune on test.
  `--review-budget/--block-budget` follow this: thresholds come from the most recent slice
  of the training window and read only the score distribution, never labels. Caveat: the
  model was fitted on that slice, so its scores there can be slightly more confident than
  on unseen data. The realised alert rate on the test window (`alert_budget.test`) is the
  honest check; if it overshoots the budget, tighten it.
- Always report the **rules-only baseline** next to the model, so you can see what the
  model actually adds.
