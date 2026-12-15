"""The README's two-minute "Start here" section must not drift from the code's output."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
ARCHITECTURE = (ROOT / "docs" / "architecture.md").read_text(encoding="utf-8")


def _first_mermaid(text: str) -> str:
    match = re.search(r"```mermaid\n(.*?)```", text, flags=re.DOTALL)
    assert match is not None
    return match.group(1)


def test_readme_and_architecture_doc_share_one_component_diagram():
    assert _first_mermaid(README) == _first_mermaid(ARCHITECTURE)


def test_readme_replay_results_match_the_golden_report():
    """The golden itself is checked against a live replay in ``test_replay_fixture.py``."""
    golden = json.loads(
        (ROOT / "tests" / "fixtures" / "paysim_preauth_fixture.report.json").read_text(
            encoding="utf-8"
        )
    )
    row = next(line for line in README.splitlines() if line.startswith("| v2 rules, fixture"))
    cells = [cell.strip() for cell in row.strip("|").split("|")]
    c = golden["confusion"]
    n, flagged = golden["transactions"], golden["flagged_count"]
    tp, fraud = c["true_positive"], c["true_positive"] + c["false_negative"]
    assert cells[1:6] == [
        str(n),
        f"{golden['fraud_prevalence']:.2%} ({fraud}/{n})",
        f"{golden['review_rate']:.2%} ({flagged}/{n})",
        f"{golden['precision']:.3f} ({tp}/{flagged})",
        f"{golden['recall']:.3f} ({tp}/{fraud})",
    ]
