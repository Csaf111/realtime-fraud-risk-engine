"""Tests for the pre-authorisation static contract audit."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

from fraud_engine.preauth import FORBIDDEN_POST_EVENT_FIELDS
from fraud_engine.preauth_rules import PreAuthTransaction

MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "audit_preauth_contract.py"
spec = importlib.util.spec_from_file_location("audit_preauth_contract", MODULE_PATH)
assert spec is not None and spec.loader is not None
audit_module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = audit_module  # dataclasses resolve annotations through sys.modules
spec.loader.exec_module(audit_module)


def test_finds_literal_subscript_and_get() -> None:
    source = """def score(txn):
    return txn["newbalanceOrig"] + txn.get("isFraud", 0)
"""
    findings = audit_module.inspect_source(source, "example.py")
    assert [(f["line"], f["field"]) for f in findings] == [(2, "isFraud"), (2, "newbalanceOrig")]


def test_ignores_safe_fields_and_comments() -> None:
    source = """# txn["newbalanceDest"] is forbidden
def score(txn):
    return txn["oldbalanceOrg"] + txn.get("amount", 0)
"""
    assert audit_module.inspect_source(source, "safe.py") == []


def test_audit_reports_existing_v1_leakage() -> None:
    report = audit_module.audit()
    assert report["contract"] == "pre-authorisation"
    assert report["status"] == "fail"
    assert any(f["field"] == "newbalanceOrig" for f in report["findings"])


@pytest.mark.parametrize(
    "expression",
    [
        'txn["newbalanceOrig"]',
        'txn.get("newbalanceOrig", 0)',
        "txn.newbalanceOrig",
        'getattr(txn, "newbalanceOrig")',
        '[txn[name] for name in ("amount", "newbalanceOrig")]',
        "Transaction(newbalanceOrig=0)",
    ],
)
def test_finds_every_direct_access_style(expression: str) -> None:
    findings = audit_module.inspect_source(f"def score(txn):\n    return {expression}\n", "x.py")
    assert findings == [{"file": "x.py", "line": 2, "field": "newbalanceOrig"}]


# --- The v2 release gate ---------------------------------------------------------------------


def test_v2_request_path_never_names_a_post_event_field() -> None:
    """The gate itself: fails if anything behind /v2/* starts using one."""
    report = audit_module.audit_v2()
    assert report["findings"] == []
    assert report["status"] == "pass"


def test_v2_audit_covers_the_real_request_path() -> None:
    report = audit_module.audit_v2()
    assert report["entry_points"] == ["api.list_preauth_rules", "api.score_v2"]
    assert {
        "api._score_preauth_served",
        "api._score_preauth_served_async",
        "preauth_rules.PreAuthTransaction",
        "preauth_rules.score_preauth",
        "preauth_rules._near_total_depletion",
        "preauth.compute_preauth_features",
        "features.saturate",
        "state.snapshot_and_record",
        "state_redis_async.snapshot_and_record",
        "idempotency.fingerprint",
    } <= set(report["scanned"])
    # The retrospective path shares helpers with v2 but is not part of it.
    assert not {"features.compute_features", "rules.DEFAULT_RULES", "schemas.Transaction"} & set(
        report["scanned"]
    )


def test_forbidden_fields_match_the_runtime_contract() -> None:
    assert audit_module.FORBIDDEN == FORBIDDEN_POST_EVENT_FIELDS
    assert not audit_module.V2_FORBIDDEN & set(PreAuthTransaction.model_fields)


@pytest.fixture
def source_tree(tmp_path: Path) -> Path:
    package = tmp_path / "src" / "fraud_engine"
    package.mkdir(parents=True)
    for path in (audit_module.ROOT / "src" / "fraud_engine").glob("*.py"):
        shutil.copy(path, package / path.name)
    return tmp_path


def _edit(root: Path, module: str, old: str, new: str) -> None:
    path = root / "src" / "fraud_engine" / module
    source = path.read_text(encoding="utf-8")
    assert source.count(old) == 1, f"{module}: expected exactly one {old!r}"
    path.write_text(source.replace(old, new), encoding="utf-8")


@pytest.mark.parametrize(
    ("module", "old", "new", "field", "reached_through"),
    [
        pytest.param(
            "preauth_rules.py",
            "return velocity.orig_txn_count >= 3",
            "return velocity.orig_txn_count >= 3 or txn.newbalanceOrig == 0",
            "newbalanceOrig",
            "preauth_rules._origin_velocity",
            id="attribute-read-in-a-rule",
        ),
        pytest.param(
            "preauth_rules.py",
            "    available_balance: float =",
            "    oldbalanceDest: float = 0\n    available_balance: float =",
            "oldbalanceDest",
            "preauth_rules.PreAuthTransaction",
            id="field-added-to-the-request-schema",
        ),
        pytest.param(
            "preauth.py",
            '"log_amount": math.log1p(amount)',
            '"log_amount": math.log1p(orig_balance_error(txn))',
            "newbalanceOrig",
            "features.orig_balance_error",
            id="v1-helper-borrowed-by-v2-features",
        ),
        pytest.param(
            "api.py",
            "async def score_v2(txn: PreAuthTransaction,",
            "async def score_v2(txn: Transaction,",
            "newbalanceDest",
            "schemas.Transaction",
            id="handler-takes-the-v1-schema",
        ),
        pytest.param(
            "api.py",
            "result = _preauth_result(txn, velocity, settings)\n    except BaseException:\n"
            "        idem.release",
            "result = eng.score_detailed(txn).result\n    except BaseException:\n"
            "        idem.release",
            "newbalanceOrig",
            "features.compute_features",
            id="v2-scored-by-the-v1-engine",
        ),
    ],
)
def test_planted_v2_leak_is_found(
    source_tree: Path, module: str, old: str, new: str, field: str, reached_through: str
) -> None:
    if "orig_balance_error" in new:
        _edit(source_tree, module, "import is_merchant,", "import orig_balance_error, is_merchant,")
    _edit(source_tree, module, old, new)
    report = audit_module.audit_v2(source_tree)
    assert report["status"] == "fail"
    assert any(
        finding["field"] == field and finding["via"].endswith(reached_through)
        for finding in report["findings"]
    )


def test_module_import_is_followed(source_tree: Path) -> None:
    _edit(
        source_tree,
        "preauth_rules.py",
        "from .state import",
        "from . import features\nfrom .state import",
    )
    _edit(
        source_tree,
        "preauth_rules.py",
        "return txn.amount >= threshold",
        "return features.dest_balance_error(txn) > threshold",
    )
    report = audit_module.audit_v2(source_tree)
    assert {finding["field"] for finding in report["findings"]} == {
        "newbalanceDest",
        "oldbalanceDest",
    }


@pytest.mark.parametrize(
    ("module", "old", "new", "message"),
    [
        ("api.py", '"/v2/', '"/v3/', "no /v2/"),
        ("preauth_rules.py", "import math\n", "import math\nfrom .features import *\n", "star"),
        ("preauth_rules.py", "import math\n", "import math\nimport fraud_engine.rules\n", "dotted"),
    ],
)
def test_audit_refuses_what_it_cannot_follow(
    source_tree: Path, module: str, old: str, new: str, message: str
) -> None:
    path = source_tree / "src" / "fraud_engine" / module
    path.write_text(path.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")
    with pytest.raises(audit_module.AuditError, match=message):
        audit_module.audit_v2(source_tree)


def test_missing_contract_module_is_an_error_not_a_pass(source_tree: Path) -> None:
    (source_tree / "src" / "fraud_engine" / "preauth.py").unlink()
    with pytest.raises(audit_module.AuditError, match="preauth"):
        audit_module.audit_v2(source_tree)


def test_cli_exit_status(capsys: pytest.CaptureFixture[str], monkeypatch) -> None:
    assert audit_module.main(["--contract", "v2", "--strict"]) == 0
    assert json.loads(capsys.readouterr().out)["target"] == "v2"
    assert audit_module.main([]) == 0  # v1 is reported, not gated
    assert audit_module.main(["--strict"]) == 1
    capsys.readouterr()

    def broken() -> dict[str, object]:
        raise audit_module.AuditError("no routes")

    monkeypatch.setattr(audit_module, "audit_v2", broken)
    assert audit_module.main(["--contract", "v2"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "contract audit failed: no routes" in captured.err
