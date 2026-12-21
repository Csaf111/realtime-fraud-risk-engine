import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from fraud_engine.paysim_audit import REQUIRED, DatasetProvenanceError, audit


def write_rows(tmp_path, rows, headers=REQUIRED):
    path = tmp_path / "sample.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)
    return path


def row(**overrides):
    item = dict.fromkeys(REQUIRED, "0")
    item.update(
        step="1",
        type="TRANSFER",
        amount="42.50",
        nameOrig="C1",
        nameDest="C2",
        isFraud="1",
        isFlaggedFraud="0",
    )
    item.update(overrides)
    return item


def test_aggregate_report_excludes_identifiers(tmp_path):
    report = audit(write_rows(tmp_path, [row(), row(step="2", isFraud="0")]))
    assert report["rows"] == 2
    assert report["fraud_prevalence"] == 0.5
    assert report["distinct_steps"] == 2
    assert "C1" not in str(report)


@pytest.mark.parametrize(
    "overrides",
    [
        {"step": "-1"},
        {"step": "1.5"},
        {"type": "UNKNOWN"},
        {"amount": "-1"},
        {"amount": "nan"},
        {"amount": "inf"},
        {"isFraud": "2"},
        {"isFlaggedFraud": "yes"},
        {"nameOrig": ""},
    ],
)
def test_rejects_invalid_values(tmp_path, overrides):
    with pytest.raises(ValueError):
        audit(write_rows(tmp_path, [row(**overrides)]))


def test_rejects_out_of_order(tmp_path):
    with pytest.raises(ValueError, match="nonchronological"):
        audit(write_rows(tmp_path, [row(step="3"), row(step="2")]))


def test_rejects_empty_dataset(tmp_path):
    with pytest.raises(ValueError, match="empty"):
        audit(write_rows(tmp_path, []))


def test_rejects_duplicate_headers(tmp_path):
    path = tmp_path / "duplicate.csv"
    path.write_text("step,step\n1,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        audit(path)


def test_rejects_extra_csv_fields(tmp_path):
    path = write_rows(tmp_path, [row()])
    with path.open("a", encoding="utf-8") as handle:
        handle.write(",".join(["0"] * (len(REQUIRED) + 1)) + "\n")
    with pytest.raises(ValueError, match="malformed"):
        audit(path)


def test_distinct_steps_counts_runs_not_rows(tmp_path):
    report = audit(
        write_rows(
            tmp_path,
            [
                row(step="0", isFraud="0"),
                row(step="0"),
                row(step="4", isFraud="0"),
                row(step="4", isFraud="0"),
                row(step="100", isFraud="0"),
            ],
        )
    )
    assert report["rows"] == 5
    assert report["min_step"] == 0
    assert report["max_step"] == 100
    assert report["distinct_steps"] == 3


def test_single_step_report(tmp_path):
    report = audit(write_rows(tmp_path, [row(step="7"), row(step="7")]))
    assert report["min_step"] == report["max_step"] == 7
    assert report["distinct_steps"] == 1


def test_flagged_vs_actual_fraud_confusion_counts(tmp_path):
    report = audit(
        write_rows(
            tmp_path,
            [
                row(step="1", type="TRANSFER", isFraud="1", isFlaggedFraud="1"),
                row(step="1", type="TRANSFER", isFraud="0", isFlaggedFraud="1"),
                row(step="2", type="CASH_OUT", isFraud="1", isFlaggedFraud="0"),
                row(step="3", type="PAYMENT", isFraud="0", isFlaggedFraud="0"),
            ],
        )
    )
    assert report["flagged_true_fraud"] == 1
    assert report["flagged_false_positive"] == 1
    assert report["unflagged_fraud"] == 1
    assert report["fraud_by_type"]["TRANSFER"] == 1
    assert report["fraud_by_type"]["CASH_OUT"] == 1
    assert report["flagged_by_type"]["TRANSFER"] == 2
    assert report["fraud_by_type"]["PAYMENT"] == 0
    assert sum(report["fraud_by_type"].values()) == report["fraud_rows"]
    assert sum(report["flagged_by_type"].values()) == report["flagged_rows"]


def test_no_fraud_or_flags_has_zero_confusion_counts(tmp_path):
    report = audit(write_rows(tmp_path, [row(isFraud="0", isFlaggedFraud="0")]))
    assert (
        report["flagged_true_fraud"],
        report["flagged_false_positive"],
        report["unflagged_fraud"],
    ) == (0, 0, 0)


# --- Provenance pinning (issue #96: dataset checksum before any evaluation) -------------

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_report_records_digest_and_size_of_the_exact_bytes_parsed(tmp_path):
    path = write_rows(tmp_path, [row(), row(step="2", isFraud="0")])
    report = audit(path)
    assert report["dataset"] == {
        "file_name": "sample.csv",
        "sha256": _digest(path),
        "size_bytes": path.stat().st_size,
        "pinned": False,
    }


def test_digest_covers_files_larger_than_one_read_chunk(tmp_path):
    rows = [row(step=str(i // 50), isFraud="0") for i in range(30_000)]
    path = write_rows(tmp_path, rows)
    assert path.stat().st_size > 1 << 20
    report = audit(path)
    assert report["rows"] == 30_000
    assert report["dataset"]["sha256"] == _digest(path)
    assert report["dataset"]["size_bytes"] == path.stat().st_size


def test_digest_includes_the_utf8_bom(tmp_path):
    path = write_rows(tmp_path, [row()])
    path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())
    report = audit(path)
    assert report["rows"] == 1
    assert report["dataset"]["sha256"] == _digest(path)


def test_matching_pin_passes_and_is_recorded(tmp_path):
    path = write_rows(tmp_path, [row()])
    pin = "SHA256:" + _digest(path).upper()
    report = audit(path, expected_sha256=pin, expected_size=path.stat().st_size)
    assert report["status"] == "passed"
    assert report["dataset"]["pinned"] is True


def test_digest_mismatch_fails_closed(tmp_path):
    path = write_rows(tmp_path, [row()])
    with pytest.raises(DatasetProvenanceError, match="expected " + "0" * 64):
        audit(path, expected_sha256="0" * 64)


def test_size_mismatch_fails_before_reading_rows(tmp_path):
    path = tmp_path / "not-a-csv.bin"
    path.write_bytes(b"\xff\xfe garbage that would fail UTF-8 decoding")
    with pytest.raises(DatasetProvenanceError, match="bytes, expected 1"):
        audit(path, expected_size=1)


def test_wrong_file_is_reported_as_wrong_file_not_as_a_bad_row(tmp_path):
    path = write_rows(tmp_path, [row(), row(step="0")])  # nonchronological
    with pytest.raises(DatasetProvenanceError) as caught:
        audit(path, expected_sha256="1" * 64)
    assert "nonchronological" in str(caught.value.__cause__)


def test_row_error_surfaces_when_the_pinned_file_itself_is_bad(tmp_path):
    path = write_rows(tmp_path, [row(), row(step="0")])
    with pytest.raises(ValueError, match="nonchronological") as caught:
        audit(path, expected_sha256=_digest(path))
    assert not isinstance(caught.value, DatasetProvenanceError)


@pytest.mark.parametrize("bad", ["", "abc", "g" * 64, "0" * 63])
def test_malformed_pin_is_rejected(tmp_path, bad):
    path = write_rows(tmp_path, [row()])
    with pytest.raises(ValueError, match="SHA-256"):
        audit(path, expected_sha256=bad)


def test_negative_expected_size_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="nonnegative"):
        audit(write_rows(tmp_path, [row()]), expected_size=-1)


def test_fixture_digest_agrees_with_the_replay_run_manifest():
    """Audit and replay identify the same file the same way, so a pin carries across."""
    golden = json.loads(
        (FIXTURES / "paysim_preauth_fixture.report.json").read_text(encoding="utf-8")
    )
    dataset = golden["manifest"]["dataset"]
    report = audit(
        FIXTURES / dataset["file_name"],
        expected_sha256=dataset["sha256"],
        expected_size=dataset["size_bytes"],
    )
    assert report["rows"] == dataset["rows_scored"]
    assert (report["min_step"], report["max_step"]) == (
        dataset["first_step"],
        dataset["last_step"],
    )
    assert report["dataset"]["sha256"] == dataset["sha256"]


def _cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "fraud_engine.paysim_audit", *map(str, args)],
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_pinned_success_prints_report(tmp_path):
    path = write_rows(tmp_path, [row()])
    result = _cli(path, "--expect-sha256", _digest(path), "--expect-size", path.stat().st_size)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["dataset"]["pinned"] is True


@pytest.mark.parametrize(
    "flags, message",
    [
        (["--expect-sha256", "f" * 64], "has sha256"),
        (["--expect-size", "3"], "expected 3"),
        (["--expect-sha256", "nope"], "64 hexadecimal"),
        (["--expect-size", "-4"], "nonnegative"),
    ],
)
def test_cli_mismatch_exits_2_without_a_report(tmp_path, flags, message):
    result = _cli(write_rows(tmp_path, [row()]), *flags)
    assert result.returncode == 2
    assert result.stdout == ""
    assert message in result.stderr
