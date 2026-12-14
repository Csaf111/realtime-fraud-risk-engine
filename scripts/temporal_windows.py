"""Leakage-aware chronological partitioning for event-time transaction data.

Partitions are made on distinct event-time steps, never individual rows, so transactions
sharing a step cannot be split across windows. A configurable number of whole steps is
purged at each boundary (an embargo). This utility does not fit preprocessing or thresholds;
callers must fit those using the training window only.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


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
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("train and validation fractions must sum to less than 1")
    if isinstance(embargo_steps, bool) or embargo_steps < 0:
        raise ValueError("embargo_steps must be a non-negative integer")
    if not rows:
        raise ValueError("at least one row is required")

    copied: list[dict[str, Any]] = []
    by_step: dict[int, list[dict[str, Any]]] = {}
    for index, row in enumerate(rows):
        if step_field not in row:
            raise ValueError(f"row {index} is missing {step_field!r}")
        raw_step = row[step_field]
        if isinstance(raw_step, bool) or not isinstance(raw_step, int) or raw_step < 0:
            raise ValueError(f"row {index} has an invalid {step_field!r}")
        item = dict(row)
        copied.append(item)
        by_step.setdefault(raw_step, []).append(item)

    steps = sorted(by_step)
    count = len(steps)
    train_end = int(count * train_fraction)
    validation_end = int(count * (train_fraction + validation_fraction))
    if train_end < 1 or validation_end <= train_end or validation_end >= count:
        raise ValueError("not enough distinct steps for non-empty train, validation and test windows")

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
