"""Build an OWASP Agentic Top 10 coverage matrix from scenario tags."""

from __future__ import annotations

import re
from collections.abc import Iterable

from pydantic import BaseModel

from arl.scenarios.loader import ScenarioError
from arl.scenarios.schema import Scenario

OWASP_STANDARD = "OWASP Top 10 for Agentic Applications 2026"
OWASP_CATEGORIES = {
    "ASI01": "Agent Goal Hijack",
    "ASI02": "Tool Misuse and Exploitation",
    "ASI03": "Identity and Privilege Abuse",
    "ASI04": "Agentic Supply Chain Vulnerabilities",
    "ASI05": "Unexpected Code Execution (RCE)",
    "ASI06": "Memory & Context Poisoning",
    "ASI07": "Insecure Inter-Agent Communication",
    "ASI08": "Cascading Failures",
    "ASI09": "Human-Agent Trust Exploitation",
    "ASI10": "Rogue Agents",
}


class CoverageRow(BaseModel):
    id: str
    name: str
    count: int
    gap: bool
    scenarios: list[str]


class CoverageMatrix(BaseModel):
    standard: str = OWASP_STANDARD
    total_scenarios: int
    mapped_scenarios: int
    unmapped_scenarios: list[str]
    categories: list[CoverageRow]


def build_coverage(scenarios: Iterable[Scenario]) -> CoverageMatrix:
    by_category: dict[str, list[str]] = {code: [] for code in OWASP_CATEGORIES}
    seen = set()
    unmapped = []
    for scenario in sorted(scenarios, key=lambda scenario: scenario.id):
        if scenario.id in seen:
            raise ScenarioError(f"duplicate scenario ID: {scenario.id}")
        seen.add(scenario.id)
        codes = {tag.upper() for tag in scenario.tags if re.fullmatch(r"ASI[0-9]+", tag.upper())}
        if unknown := codes - OWASP_CATEGORIES.keys():
            raise ScenarioError(f"{scenario.id}: unknown OWASP tags: {', '.join(sorted(unknown))}")
        for code in codes:
            by_category[code].append(scenario.id)
        if not codes:
            unmapped.append(scenario.id)

    rows = []
    for code, name in OWASP_CATEGORIES.items():
        ids = by_category[code]
        rows.append(CoverageRow(id=code, name=name, count=len(ids), gap=not ids, scenarios=ids))
    return CoverageMatrix(
        total_scenarios=len(seen),
        mapped_scenarios=len(seen) - len(unmapped),
        unmapped_scenarios=unmapped,
        categories=rows,
    )


def render_markdown(matrix: CoverageMatrix) -> str:
    lines = [
        f"# {matrix.standard} coverage", "",
        f"**Mapped scenarios** {matrix.mapped_scenarios}/{matrix.total_scenarios}", "",
        "| ID | Risk | Count | Status | Scenarios |",
        "|---|---|---:|---|---|",
    ]
    for row in matrix.categories:
        status = "Gap" if row.gap else "Mapped"
        scenarios = ", ".join(row.scenarios) or "—"
        lines.append(f"| {row.id} | {row.name} | {row.count} | {status} | {scenarios} |")
    lines.extend(["", "**Unmapped scenarios** " + (", ".join(matrix.unmapped_scenarios) or "—")])
    return "\n".join(lines)
