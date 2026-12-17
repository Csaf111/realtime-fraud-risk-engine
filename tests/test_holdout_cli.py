"""End-to-end CSV holdout reporting, including adversarial inputs."""

import csv
import json

import pytest

from fraud_engine.holdout_cli import evaluate_csv, main


def write_rows(tmp_path, rows):
    path = tmp_path / "scores.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["step", "score", "isFraud"])
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_temporal_partitions_exclude_embargo(tmp_path):
    # Labels must be written as "1"/"0": str(bool) gives "True"/"False", which the loader
    # (correctly) rejects as an invalid label.
    path = write_rows(
        tmp_path,
        [{"step": i, "score": i / 40, "isFraud": str(int(i % 4 == 0))} for i in range(1, 41)],
    )
    report = evaluate_csv(path, budgets=(0.1,))
    assert report["source_rows"] == 40
    assert report["embargoed_records"] > 0
    included = sum(report[key]["records"] for key in ("train", "validation", "test"))
    assert included + report["embargoed_records"] == 40
    assert report["test"]["alert_budgets"]["0.1"]["alerts"] >= 1


@pytest.mark.parametrize(
    "score,label",
    [
        ("nan", "0"),
        ("inf", "0"),
        ("-0.1", "0"),
        ("1.1", "0"),
        ("0.5", "2"),
        ("0.5", "1.0"),
    ],
)
def test_invalid_score_or_label_rejected(tmp_path, score, label):
    path = write_rows(
        tmp_path,
        [
            {"step": i, "score": score if i == 1 else "0.5", "isFraud": label if i == 1 else "0"}
            for i in range(1, 41)
        ],
    )
    with pytest.raises(ValueError, match="invalid row"):
        evaluate_csv(path)


def test_out_of_order_rejected(tmp_path):
    path = write_rows(
        tmp_path, [{"step": 41 - i, "score": "0.5", "isFraud": "0"} for i in range(1, 41)]
    )
    with pytest.raises(ValueError, match="ordered"):
        evaluate_csv(path)


def _valid_csv(tmp_path):
    return write_rows(
        tmp_path, [{"step": i, "score": i / 200, "isFraud": str(i % 2)} for i in range(1, 201)]
    )


def test_main_prints_default_budgets(tmp_path, capsys):
    main([str(_valid_csv(tmp_path))])
    report = json.loads(capsys.readouterr().out)
    assert report["source_rows"] == 200
    assert list(report["test"]["alert_budgets"]) == ["0.001", "0.005", "0.01"]


def test_main_accepts_budgets_and_split_options(tmp_path, capsys):
    args = ["--train-fraction", "0.5", "--validation-fraction", "0.25", "--embargo-steps", "0"]
    main([str(_valid_csv(tmp_path)), *args, "--budget", "0.1", "--budget", "0.5"])
    report = json.loads(capsys.readouterr().out)
    assert [report[k]["records"] for k in ("train", "validation", "test")] == [100, 50, 50]
    assert [b["alerts"] for b in report["test"]["alert_budgets"].values()] == [5, 25]


@pytest.mark.parametrize(
    ("content", "args", "message"),
    [
        (None, [], "No such file"),
        (b"step,score\n1,0.5\n", [], "missing columns: ['isFraud']"),
        (b"step,score,isFraud\n1,nan,0\n", [], "invalid row 2"),
        (b"step,score,isFraud\n\xff,0.5,0\n", [], "codec can't decode"),
        (b"step,score,isFraud\n1,0.5,0\n", [], "Not enough distinct steps"),
        ("valid", ["--budget", "1.5"], "budgets must be"),
        ("valid", ["--train-fraction", "0.9"], "must leave a test partition"),
    ],
)
def test_main_reports_bad_input_without_traceback_or_partial_output(
    tmp_path, capsys, content, args, message
):
    path = tmp_path / "scores.csv"
    if content == "valid":
        path = _valid_csv(tmp_path)
    elif content is not None:
        path.write_bytes(content)
    with pytest.raises(SystemExit) as exit_info:
        main([str(path), *args])
    captured = capsys.readouterr()
    assert exit_info.value.code == 2
    assert captured.out == ""
    assert captured.err.startswith("holdout evaluation failed: ")
    assert message in captured.err
