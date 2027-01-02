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
    ci = report["confidence_95"]

    def interval(rate: str) -> str:
        lower, upper = ci[rate]
        return f"95% CI {lower:.3f}\u2013{upper:.3f}"  # en dash, as in the README

    return [
        str(n),
        f"{report['fraud_prevalence']:.2%} ({fraud}/{n})",
        f"{report['review_rate']:.2%} ({flagged}/{n})",
        f"{report['precision']:.3f} ({tp}/{flagged}; {interval('precision')})",
        f"{report['recall']:.3f} ({tp}/{fraud}; {interval('recall')})",
        f"{average_precision:.3f}",
    ]


def _money(value: float) -> str:
    return f"{int(value):,}" if value == int(value) else f"{value:,.2f}"


def _value_cells(value: dict[str, Any]) -> list[str]:
    return [
        f"{value['value_recall']:.2%} ({_money(value['fraud_value_flagged'])} / "
        f"{_money(value['fraud_value'])})",
        f"{value['legitimate_value_flag_rate']:.2%} ({_money(value['legitimate_value_flagged'])} / "
        f"{_money(value['legitimate_value'])})",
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
        assert cells[7:9] == _value_cells(report["value"])


# --------------------------------------------------------------------------------------
# Navigation: a reviewer must be able to reach every doc and find every module.


def _section(text: str, heading: str) -> str:
    match = re.search(rf"^## {re.escape(heading)}\n(.*?)(?=^## |\Z)", text, flags=re.M | re.S)
    assert match is not None, f"README has no '## {heading}' section"
    return match.group(1)


def _without_code(text: str) -> str:
    return re.sub(r"```.*?```", "", text, flags=re.DOTALL)


def _github_anchor(heading: str) -> str:
    """GitHub's heading slug: lower-case, punctuation dropped, spaces to hyphens."""
    text = re.sub(r"`|\[([^\]]*)\]\([^)]*\)", r"\1", heading).strip().lower()
    return re.sub(r"[^\w\- ]", "", text).replace(" ", "-")


def _anchors(path: Path) -> set[str]:
    seen: dict[str, int] = {}
    anchors = set()
    for match in re.finditer(r"^#{1,6} (.+)$", _without_code(path.read_text("utf-8")), re.M):
        slug = _github_anchor(match.group(1))
        count = seen.get(slug, 0)
        seen[slug] = count + 1
        anchors.add(slug if count == 0 else f"{slug}-{count}")
    return anchors


DOCS = sorted((ROOT / "docs").glob("*.md"))


def test_every_doc_is_listed_in_the_readme_documentation_map():
    listed = set(re.findall(r"\]\(docs/([\w.-]+\.md)\)", _section(README, "Documentation")))
    assert listed == {p.name for p in DOCS}


def test_project_layout_names_every_module_and_script():
    layout = _section(README, "Project layout")
    modules = [p.name for p in (ROOT / "src" / "fraud_engine").glob("*.py")]
    scripts = [
        p.name
        for p in (ROOT / "scripts").iterdir()
        if p.is_file() and not p.name.startswith("sample_")
    ]
    missing = [
        name
        for name in (*modules, *scripts)
        if name != "__init__.py" and not re.search(rf"\b{re.escape(name)}\b", layout)
    ]
    assert missing == []
    assert "sample_*.json" in layout


def test_relative_links_in_readme_and_docs_resolve():
    broken = []
    for page in (ROOT / "README.md", *DOCS):
        for target in re.findall(r"\]\(([^)\s]+)\)", _without_code(page.read_text("utf-8"))):
            if re.match(r"[a-z][a-z0-9+.-]*:", target):  # http:, https:, mailto:
                continue
            path, _, fragment = target.partition("#")
            resolved = (page.parent / path).resolve() if path else page
            if not resolved.exists():
                broken.append(f"{page.name}: {target} (no such file)")
            elif fragment and resolved.suffix == ".md" and fragment not in _anchors(resolved):
                broken.append(f"{page.name}: {target} (no such heading)")
    assert broken == []


def test_anchor_slugs_follow_github_rules():
    assert _github_anchor("Streaming mode (Kafka skeleton)") == "streaming-mode-kafka-skeleton"
    assert _github_anchor("CI/CD and branches") == "cicd-and-branches"
    assert _github_anchor("Pinning the model artifact (SHA-256)") == (
        "pinning-the-model-artifact-sha-256"
    )
    assert _github_anchor("`FRE_*` settings") == "fre_-settings"
