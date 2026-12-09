"""Tests for the PaySim replay contract and evaluation helpers."""

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.replay_paysim_preauth import (
    build_request,
    evaluate,
    evaluate_by_type,
    run,
    tokenise,
)


class ReplayContractTests(unittest.TestCase):
    def setUp(self):
        self.row = {
            "step": "7",
            "type": "TRANSFER",
            "amount": "125.50",
            "nameOrig": "C100",
            "oldbalanceOrg": "500.00",
            "nameDest": "C200",
            "newbalanceOrig": "374.50",
            "oldbalanceDest": "0",
            "newbalanceDest": "125.50",
            "isFraud": "1",
            "isFlaggedFraud": "0",
        }
        self.key = b"a-stable-test-key-with-at-least-32-bytes"

    def test_payload_contains_only_decision_time_contract_fields(self):
        payload = build_request(self.row, 2, self.key)
        self.assertEqual(
            set(payload),
            {
                "transaction_id",
                "step",
                "type",
                "amount",
                "nameOrig",
                "available_balance",
                "nameDest",
            },
        )
        self.assertEqual(payload["available_balance"], 500.0)

    def test_account_tokens_are_stable_and_not_raw_identifiers(self):
        first = tokenise("C100", self.key)
        self.assertEqual(first, tokenise("C100", self.key))
        self.assertNotEqual(first, "C100")
        self.assertNotEqual(first, tokenise("C100", b"different-key-with-at-least-32-bytes"))

    def test_invalid_numeric_and_type_values_are_rejected(self):
        invalid_values = (
            ("amount", "nan"),
            ("oldbalanceOrg", "-1"),
            ("step", "-2"),
            ("type", "UNKNOWN"),
        )
        for field, value in invalid_values:
            with self.subTest(field=field), self.assertRaises(ValueError):
                build_request({**self.row, field: value}, 2, self.key)

    def test_evaluation_metrics(self):
        report = evaluate([(1, 1), (0, 1), (1, 0), (0, 0)])
        self.assertEqual(
            report["confusion"],
            {
                "true_positive": 1,
                "false_positive": 1,
                "false_negative": 1,
                "true_negative": 1,
            },
        )
        self.assertEqual(report["precision"], 0.5)
        self.assertEqual(report["recall"], 0.5)
        self.assertEqual(report["review_rate"], 0.5)

    def test_undefined_precision_and_recall_are_reported_as_null(self):
        no_flags = evaluate([(0, 0), (1, 0)])
        no_fraud = evaluate([(0, 1), (0, 0)])
        empty = evaluate([])
        self.assertIsNone(no_flags["precision"])
        self.assertEqual(no_flags["recall"], 0.0)
        self.assertEqual(no_fraud["precision"], 0.0)
        self.assertIsNone(no_fraud["recall"])
        self.assertIsNone(empty["precision"])
        self.assertIsNone(empty["recall"])

    def test_metrics_are_reported_independently_by_transaction_type(self):
        report = evaluate_by_type(
            {
                "PAYMENT": [(1, 1), (0, 0)],
                "TRANSFER": [(1, 0), (0, 1)],
            }
        )
        self.assertEqual(report["PAYMENT"]["precision"], 1.0)
        self.assertEqual(report["PAYMENT"]["recall"], 1.0)
        self.assertEqual(report["TRANSFER"]["precision"], 0.0)
        self.assertEqual(report["TRANSFER"]["recall"], 0.0)

    def test_run_sends_only_allowlisted_fields_and_writes_delayed_outcome(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "sample.csv"
            output = Path(directory) / "events.jsonl"
            with source.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(self.row))
                writer.writeheader()
                writer.writerow(self.row)

            def fake_score(endpoint, payload, api_key):
                self.assertEqual(
                    set(payload),
                    {
                        "transaction_id",
                        "step",
                        "type",
                        "amount",
                        "nameOrig",
                        "available_balance",
                        "nameDest",
                    },
                )
                self.assertNotIn("isFraud", payload)
                self.assertNotIn("newbalanceOrig", payload)
                return {"decision": "REVIEW", "risk_score": 0.6, "model_version": "rules-v2"}

            with patch(
                "scripts.replay_paysim_preauth.post_score",
                side_effect=fake_score,
            ):
                report = run(source, output, "http://localhost:8000", None, self.key, None)
            self.assertEqual(report["transactions"], 1)
            self.assertEqual(report["recall"], 1.0)
            self.assertEqual(report["review_rate"], 1.0)
            self.assertIn('"is_fraud":1', output.read_text(encoding="utf-8"))

    def test_run_rejects_out_of_order_steps(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "sample.csv"
            output = Path(directory) / "events.jsonl"
            with source.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(self.row))
                writer.writeheader()
                writer.writerow(self.row)
                writer.writerow({**self.row, "step": "6"})
            with (
                patch(
                    "scripts.replay_paysim_preauth.post_score",
                    return_value={"decision": "APPROVE"},
                ),
                self.assertRaisesRegex(ValueError, "not ordered"),
            ):
                run(source, output, "http://localhost:8000", None, self.key, None)


if __name__ == "__main__":
    unittest.main()
