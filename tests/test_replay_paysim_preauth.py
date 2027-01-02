"""Tests for the PaySim replay contract and evaluation helpers."""

import csv
import hashlib
import io
import json
import subprocess
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from scripts.replay_paysim_preauth import (
    build_request,
    check_score_response,
    evaluate,
    evaluate_by_type,
    get_rulebook,
    git_revision,
    rulebook_digest,
    run,
    tokenise,
)

from fraud_engine.preauth_rules import preauth_rulebook

RULEBOOK = [
    {"code": "P02", "description": "second", "points": 0.3},
    {"code": "P01", "description": "first", "points": 0.5},
]
CODE = {"revision": "0123456789abcdef0123456789abcdef01234567", "dirty": False}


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
                return {
                    "decision": "REVIEW",
                    "risk_score": 0.6,
                    "model_version": "rules-v2",
                    "rule_hits": [{"code": "P01"}, {"code": "P02"}],
                }

            with (
                patch(
                    "scripts.replay_paysim_preauth.post_score",
                    side_effect=fake_score,
                ),
                patch("scripts.replay_paysim_preauth.get_rulebook", return_value=RULEBOOK),
            ):
                report = run(source, output, "http://localhost:8000", None, self.key, None, CODE)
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
                    return_value={"decision": "APPROVE", "rule_hits": []},
                ),
                patch("scripts.replay_paysim_preauth.get_rulebook", return_value=RULEBOOK),
                self.assertRaisesRegex(ValueError, "not ordered"),
            ):
                run(source, output, "http://localhost:8000", None, self.key, None, CODE)


class ScoreResponseContractTests(unittest.TestCase):
    def test_accepts_valid_decisions_and_score_boundaries(self):
        for decision in ("APPROVE", "REVIEW", "BLOCK"):
            for score in (0.0, 0.5, 1.0):
                with self.subTest(decision=decision, score=score):
                    body = {
                        "decision": decision,
                        "risk_score": score,
                        "model_version": "preauth-v2",
                        "rule_hits": [],
                    }
                    self.assertEqual(check_score_response(body), body)

    def test_rejects_non_object_and_unknown_decision(self):
        for body in (None, [], "BLOCK", {}, {"decision": "ALLOW"}):
            with self.subTest(body=body), self.assertRaises(RuntimeError):
                check_score_response(body)

    def test_rejects_invalid_risk_scores(self):
        for score in (True, "0.5", float("nan"), float("inf"), -0.01, 1.01, None):
            body = {
                "decision": "REVIEW",
                "risk_score": score,
                "model_version": "preauth-v2",
            }
            with self.subTest(score=score), self.assertRaisesRegex(RuntimeError, "risk_score"):
                check_score_response(body)

    def test_rejects_missing_or_blank_model_version(self):
        for version in (None, "", "   ", 2):
            body = {"decision": "APPROVE", "risk_score": 0.2, "model_version": version}
            with (
                self.subTest(version=version),
                self.assertRaisesRegex(RuntimeError, "model_version"),
            ):
                check_score_response(body)


class _FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


class ReplayManifestTests(unittest.TestCase):
    def setUp(self):
        self.key = b"a-stable-test-key-with-at-least-32-bytes"
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        base = {
            "type": "PAYMENT",
            "amount": "10.00",
            "nameOrig": "C1",
            "oldbalanceOrg": "100.00",
            "nameDest": "M1",
            "newbalanceOrig": "90.00",
            "isFraud": "0",
            "isFlaggedFraud": "0",
        }
        self.rows = [
            {**base, "step": "3"},
            {**base, "step": "3", "type": "TRANSFER", "isFraud": "1"},
            {**base, "step": "5"},
        ]
        self.source = Path(self.directory.name) / "fixture.csv"
        with self.source.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["step", *base])
            writer.writeheader()
            writer.writerows(self.rows)

    def _run(self, limit=None, rulebook=RULEBOOK, api_key=None):
        def fake_score(endpoint, payload, key):
            decision = "REVIEW" if payload["type"] == "TRANSFER" else "APPROVE"
            hits = [{"code": "P01"}] if payload["type"] == "TRANSFER" else []
            return {
                "decision": decision,
                "risk_score": 0.1,
                "model_version": "preauth-v2",
                "rule_hits": hits,
            }

        output = Path(self.directory.name) / "events.jsonl"
        with (
            patch("scripts.replay_paysim_preauth.post_score", side_effect=fake_score),
            patch("scripts.replay_paysim_preauth.get_rulebook", return_value=rulebook),
        ):
            return run(self.source, output, "http://api:8000/", api_key, self.key, limit, CODE)

    def test_manifest_records_dataset_identity_parameters_and_policy(self):
        manifest = self._run(api_key="secret-scoring-key")["manifest"]
        self.assertEqual(manifest["schema_version"], 1)
        self.assertEqual(
            manifest["dataset"],
            {
                "file_name": "fixture.csv",
                "sha256": hashlib.sha256(self.source.read_bytes()).hexdigest(),
                "size_bytes": self.source.stat().st_size,
                "rows_scored": 3,
                "first_step": 3,
                "last_step": 5,
            },
        )
        self.assertIsNone(manifest["replay"]["limit"])
        self.assertTrue(manifest["replay"]["api_key_used"])
        self.assertEqual(manifest["replay"]["scoring_endpoint"], "/v2/score")
        self.assertIsNone(manifest["replay"]["random_seed"])
        self.assertEqual(manifest["service"]["rule_codes"], ["P01", "P02"])
        self.assertEqual(manifest["service"]["rulebook_sha256"], rulebook_digest(RULEBOOK))
        self.assertEqual(manifest["service"]["model_versions"], ["preauth-v2"])
        self.assertEqual(manifest["code"], CODE)

    def test_manifest_never_records_secrets_or_raw_identifiers(self):
        serialised = json.dumps(self._run(api_key="secret-scoring-key"))
        self.assertNotIn("secret-scoring-key", serialised)
        self.assertNotIn(self.key.decode(), serialised)
        self.assertNotIn('"C1"', serialised)
        self.assertNotIn('"M1"', serialised)
        self.assertNotIn("api:8000", serialised)
        self.assertNotIn("http://", serialised)

    def test_limit_is_recorded_and_bounds_the_step_range(self):
        manifest = self._run(limit=2)["manifest"]
        self.assertEqual(manifest["replay"]["limit"], 2)
        self.assertEqual(manifest["dataset"]["rows_scored"], 2)
        self.assertEqual(manifest["dataset"]["last_step"], 3)
        # The checksum identifies the whole source file, not just the scored prefix.
        self.assertEqual(
            manifest["dataset"]["sha256"], hashlib.sha256(self.source.read_bytes()).hexdigest()
        )

    def test_identical_inputs_produce_byte_identical_reports(self):
        first = json.dumps(self._run(), indent=2)
        second = json.dumps(self._run(), indent=2)
        self.assertEqual(first, second)

    def test_a_policy_change_changes_the_manifest(self):
        changed = [{**RULEBOOK[0], "points": 0.4}, RULEBOOK[1]]
        self.assertNotEqual(
            self._run()["manifest"]["service"]["rulebook_sha256"],
            self._run(rulebook=changed)["manifest"]["service"]["rulebook_sha256"],
        )

    def test_empty_replay_has_null_step_range(self):
        with self.source.open("w", newline="", encoding="utf-8") as handle:
            csv.DictWriter(handle, fieldnames=list(self.rows[0])).writeheader()
        manifest = self._run()["manifest"]
        self.assertEqual(manifest["dataset"]["rows_scored"], 0)
        self.assertIsNone(manifest["dataset"]["first_step"])
        self.assertIsNone(manifest["dataset"]["last_step"])

    def test_unreachable_rulebook_fails_before_any_transaction_is_scored(self):
        output = Path(self.directory.name) / "events.jsonl"
        with (
            patch("scripts.replay_paysim_preauth.post_score") as score,
            patch(
                "scripts.replay_paysim_preauth.get_rulebook",
                side_effect=RuntimeError("rulebook endpoint unavailable"),
            ),
            self.assertRaisesRegex(RuntimeError, "rulebook"),
        ):
            run(self.source, output, "http://api:8000", None, self.key, None, CODE)
        score.assert_not_called()

    def test_rulebook_digest_is_canonical(self):
        reordered_keys = [
            {"points": r["points"], "description": r["description"], "code": r["code"]}
            for r in RULEBOOK
        ]
        self.assertEqual(rulebook_digest(RULEBOOK), rulebook_digest(reordered_keys))
        self.assertRegex(rulebook_digest(preauth_rulebook()), r"^[0-9a-f]{64}$")

    def test_get_rulebook_parses_the_served_rulebook_and_sends_the_key(self):
        body = json.dumps(preauth_rulebook()).encode()
        with patch(
            "scripts.replay_paysim_preauth.urllib.request.urlopen",
            return_value=_FakeResponse(body),
        ) as urlopen:
            rulebook = get_rulebook("http://api:8000/", "k")
        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "http://api:8000/v2/rules")
        self.assertEqual(request.get_header("Authorization"), "Bearer k")
        self.assertEqual(rulebook, preauth_rulebook())

    def test_get_rulebook_rejects_invalid_and_failed_responses(self):
        failures = (
            _FakeResponse(b'{"code": "P01"}'),
            _FakeResponse(b'[{"description": "no code"}]'),
            urllib.error.URLError("refused"),
            urllib.error.HTTPError("http://api/v2/rules", 500, "boom", None, None),
        )
        for failure in failures:
            kwargs = (
                {"side_effect": failure}
                if isinstance(failure, Exception)
                else {"return_value": failure}
            )
            with (
                self.subTest(failure=repr(failure)),
                patch("scripts.replay_paysim_preauth.urllib.request.urlopen", **kwargs),
                self.assertRaises(RuntimeError),
            ):
                get_rulebook("http://api:8000", None)

    def test_git_revision_reports_the_checkout(self):
        code = git_revision(Path(__file__).resolve().parent)
        if code["revision"] is None:
            self.skipTest("not running inside a git checkout")
        self.assertRegex(code["revision"], r"^[0-9a-f]{40}$")
        self.assertIsInstance(code["dirty"], bool)

    def test_git_revision_degrades_to_null_without_git(self):
        for error in (OSError("no git"), subprocess.CalledProcessError(128, "git")):
            with (
                self.subTest(error=repr(error)),
                patch("scripts.replay_paysim_preauth.subprocess.run", side_effect=error),
            ):
                self.assertEqual(git_revision(), {"revision": None, "dirty": None})


if __name__ == "__main__":
    unittest.main()
