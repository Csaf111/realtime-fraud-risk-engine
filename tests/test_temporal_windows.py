"""Tests for leakage-aware temporal window partitioning."""
from __future__ import annotations

import unittest

from scripts.temporal_windows import split_by_step


class TemporalWindowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = [
            {"step": step, "transaction_id": f"tx-{step}-{n}"}
            for step in range(20)
            for n in range(2)
        ]

    def test_groups_same_step_and_purges_boundary_steps(self) -> None:
        result = split_by_step(self.rows, train_fraction=0.6, validation_fraction=0.2, embargo_steps=1)
        train = {row["step"] for row in result.train}
        validation = {row["step"] for row in result.validation}
        test = {row["step"] for row in result.test}
        self.assertTrue(train.isdisjoint(validation))
        self.assertTrue(train.isdisjoint(test))
        self.assertTrue(validation.isdisjoint(test))
        self.assertEqual(result.embargoed_steps, (12, 16))
        self.assertEqual(len(result.train), 12)
        self.assertEqual(len(result.validation), 6)
        self.assertEqual(len(result.test), 6)

    def test_is_deterministic_and_preserves_source_rows(self) -> None:
        first = split_by_step(self.rows)
        second = split_by_step(self.rows)
        self.assertEqual(first, second)
        all_ids = [r["transaction_id"] for part in (first.train, first.validation, first.test) for r in part]
        self.assertEqual(len(all_ids), len(set(all_ids)))
        self.assertEqual(len(all_ids) + len(first.embargoed_steps) * 2, len(self.rows))

    def test_rejects_invalid_fractions_and_embargo(self) -> None:
        with self.assertRaises(ValueError):
            split_by_step(self.rows, train_fraction=0.8, validation_fraction=0.3)
        with self.assertRaises(ValueError):
            split_by_step(self.rows, embargo_steps=-1)
        with self.assertRaises(ValueError):
            split_by_step(self.rows, embargo_steps=True)

    def test_rejects_missing_or_invalid_steps(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing"):
            split_by_step([{"transaction_id": "x"}])
        with self.assertRaisesRegex(ValueError, "invalid"):
            split_by_step([{"step": True}])

    def test_rejects_too_few_steps_for_requested_windows(self) -> None:
        with self.assertRaises(ValueError):
            split_by_step([{"step": 1}, {"step": 2}, {"step": 3}])


if __name__ == "__main__":
    unittest.main()
