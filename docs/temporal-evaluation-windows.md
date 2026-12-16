# Temporal evaluation windows

The replay report currently evaluates one chronological stream against a fixed v2 rules
policy. This helper provides a deterministic, purged partition for later experiments:
60% of distinct event-time steps for training, 20% for validation, and the remainder for
held-out testing by default, with one distinct step embargoed at each boundary.

## Why split by step?

PaySim's `step` is the event-time unit. Multiple transactions share a step, so splitting
individual rows can place simultaneous events on opposite sides of a boundary. The helper
groups all rows at a step and keeps each group together. The embargo removes whole step
buckets between windows to reduce leakage from short-range temporal dependence.

## Usage

```python
from scripts.temporal_windows import split_by_step

windows = split_by_step(rows, train_fraction=0.60, validation_fraction=0.20, embargo_steps=1)
```

The returned windows contain copied row dictionaries. `embargoed_steps` and
`boundaries` make the exact partition auditable. The function rejects invalid or
insufficient partitions rather than silently returning an empty window.

## Important limitations

This is a partitioning primitive, not a complete model-training pipeline. It does not
fit encoders, imputers, feature selection, calibration or decision thresholds. Any such
operation must be fitted on training data only; validation may select policy parameters,
and the test window must remain untouched until final evaluation. For the rules-only v2
policy, do not claim that the train window trained the rules: use it only to establish
the time boundary and use validation only for explicitly documented policy selection.

PaySim is synthetic. Metrics from it are not evidence of production payment performance.
