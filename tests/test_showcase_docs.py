"""The README's two-minute "Start here" section must not drift from the code's output."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
ARCHITECTURE = (ROOT / "docs" / "architecture.md").read_text(encoding="utf-8")


def _first_mermaid(text: str) -> str:
    match = re.search(r"```mermaid\n(.*?)```", text, flags=re.DOTALL)
    assert match is not None
    return match.group(1)


def test_readme_and_architecture_doc_share_one_component_diagram():
    assert _first_mermaid(README) == _first_mermaid(ARCHITECTURE)


def _expected_cells(report: dict[str, Any], average_precision: float) -> list[str]:
    c = report["confusion"]
    n, flagged = report["transactions"], report["flagged_count"]
    tp, fraud = c["true_positive"], c["true_positive"] + c["false_negative"]
    return [
        str(n),
        f"{report['fraud_prevalence']:.2%} ({fraud}/{n})",
        f"{report['review_rate']:.2%} ({flagged}/{n})",
        f"{report['precision']:.3f} ({tp}/{flagged})",
        f"{report['recall']:.3f} ({tp}/{fraud})",
        f"{average_precision:.3f}",
    ]


def test_readme_replay_results_match_the_golden_report():
    """The golden itself is checked against a live replay in ``test_replay_fixture.py``."""
    golden = json.loads(
        (ROOT / "tests" / "fixtures" / "paysim_preauth_fixture.report.json").read_text(
            encoding="utf-8"
        )
    )
    comparison = golden["baseline_comparison"]
    for prefix, report, ap in (
        ("| v2 rules, fixture", golden, golden["average_precision"]),
        (
            "| Baseline: amount",
            comparison["baseline"],
            comparison["average_precision"]["baseline"],
        ),
    ):
        row = next(line for line in README.splitlines() if line.startswith(prefix))
        cells = [cell.strip() for cell in row.strip("|").split("|")]
        assert cells[1:7] == _expected_cells(report, ap)
