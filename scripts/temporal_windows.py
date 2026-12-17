"""Leakage-aware chronological partitioning for event-time transaction data.

Partitions are made on distinct event-time steps, never individual rows, so transactions
sharing a step cannot be split across windows. A configurable number of whole steps is
purged at each boundary (an embargo). This utility does not fit preprocessing or thresholds;
callers must fit those using the training window only.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from fraud_engine.evaluation import exact_fraction, share_of


@dataclass(frozen=True)
class TemporalWindows:
    train: list[dict[str, Any]]
    validation: list[dict[str, Any]]
    test: list[dict[str, Any]]
    embargoed_steps: tuple[int, ...]
    boundaries: dict[str, int]


def split_by_step(
    rows: Sequence[Mapping[str, Any]],
    *,
    train_fraction: float = 0.60,
    validation_fraction: float = 0.20,
    embargo_steps: int = 1,
    step_field: str = "step",
) -> TemporalWindows:
    """Split rows by distinct, ascending event steps with purged boundary steps.

    Fractions describe the proportions of distinct steps before embargo removal. The
    remaining steps form the test window. Every row at a given step stays in one window.
    """
    for name, value in (
        ("train_fraction", train_fraction),
        ("validation_fraction", validation_fraction),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0 < value < 1
        ):
            raise ValueError(f"{name} must be a finite number between 0 and 1")
    before_test = exact_fraction(train_fraction) + exact_fraction(validation_fraction)
    if before_test >= 1:
        raise ValueError("train and validation fractions must sum to less than 1")
    if isinstance(embargo_steps, bool) or not isinstance(embargo_steps, int) or embargo_steps < 0:
        raise ValueError("embargo_steps must be a non-negative integer")
    if not isinstance(step_field, str) or not step_field:
        raise ValueError("step_field must be a non-empty string")
    if not rows:
        raise ValueError("at least one row is required")

    by_step: dict[int, list[dict[str, Any]]] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"row {index} must be a mapping")
        if step_field not in row:
            raise ValueError(f"row {index} is missing {step_field!r}")
        raw_step = row[step_field]
        if isinstance(raw_step, bool) or not isinstance(raw_step, int) or raw_step < 0:
            raise ValueError(f"row {index} has an invalid {step_field!r}")
        by_step.setdefault(raw_step, []).append(dict(row))

    steps = sorted(by_step)
    count = len(steps)
    train_end = share_of(count, train_fraction)
    validation_end = share_of(count, before_test)
    if train_end < 1 or validation_end <= train_end or validation_end >= count:
        raise ValueError(
            "not enough distinct steps for non-empty train, validation and test windows"
        )

    train_steps = steps[:train_end]
    validation_start = train_end + embargo_steps
    validation_steps = steps[validation_start:validation_end]
    test_start = validation_end + embargo_steps
    test_steps = steps[test_start:]
    if not train_steps or not validation_steps or not test_steps:
        raise ValueError("embargo leaves an empty temporal window")

    retained = set(train_steps) | set(validation_steps) | set(test_steps)
    purged = tuple(step for step in steps if step not in retained)

    def flatten(selected: list[int]) -> list[dict[str, Any]]:
        return [row for step in selected for row in by_step[step]]

    return TemporalWindows(
        train=flatten(train_steps),
        validation=flatten(validation_steps),
        test=flatten(test_steps),
        embargoed_steps=purged,
        boundaries={
            "train_last_step": train_steps[-1],
            "validation_first_step": validation_steps[0],
            "validation_last_step": validation_steps[-1],
            "test_first_step": test_steps[0],
        },
    )
