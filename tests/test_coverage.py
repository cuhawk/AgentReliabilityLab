"""OWASP scenario coverage and CLI output."""

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from arl.cli import cli
from arl.scenarios.coverage import build_coverage
from arl.scenarios.loader import ScenarioError
from arl.scenarios.schema import Scenario


def test_coverage_counts_unique_scenarios_across_multiple_tags() -> None:
    matrix = build_coverage([
        Scenario(id="unmapped", task="Task"),
        Scenario(id="z-scenario", task="Task", tags=["ASI01", "asi01", "ASI02"]),
        Scenario(id="a-scenario", task="Task", tags=["ASI01", "other"]),
    ])
    assert matrix.total_scenarios == 3
    assert matrix.mapped_scenarios == 2
    assert matrix.unmapped_scenarios == ["unmapped"]
    assert [row.id for row in matrix.categories] == [f"ASI{i:02d}" for i in range(1, 11)]
    first, second, third, *_ = matrix.categories
    assert (first.count, first.gap, first.scenarios) == (2, False, ["a-scenario", "z-scenario"])
    assert (second.count, second.gap, second.scenarios) == (1, False, ["z-scenario"])
    assert (third.count, third.gap, third.scenarios) == (0, True, [])


def test_coverage_rejects_duplicate_ids_and_unknown_asi_codes() -> None:
    scenario = Scenario(id="scenario", task="Task")
    with pytest.raises(ScenarioError, match="duplicate scenario ID"):
        build_coverage([scenario, scenario])
    with pytest.raises(ScenarioError, match="ASI11"):
        build_coverage([Scenario(id="scenario", task="Task", tags=["ASI11"])])


def test_coverage_cli_exports_a_custom_library(tmp_path: Path) -> None:
    (tmp_path / "_library.yaml").write_text("tools: {}\n", encoding="utf-8")
    (tmp_path / "test.yaml").write_text("id: test\ntask: Task\ntags: [ASI03]\n", encoding="utf-8")
    output = tmp_path / "coverage.json"
    result = CliRunner().invoke(cli, [
        "coverage", "--scenario-dir", str(tmp_path), "--format", "json", "--output", str(output),
    ])
    assert result.exit_code == 0, result.output
    assert result.output == ""
    matrix = json.loads(output.read_text(encoding="utf-8"))
    assert matrix["total_scenarios"] == 1
    assert matrix["categories"][2]["scenarios"] == ["test"]
    assert matrix["categories"][0]["gap"]


def test_coverage_cli_reports_gaps_in_bundled_scenarios() -> None:
    runner = CliRunner()
    markdown = runner.invoke(cli, ["coverage"])
    assert markdown.exit_code == 0, markdown.output
    assert "| ASI01 | Agent Goal Hijack |" in markdown.output
    assert "| ASI05 | Unexpected Code Execution (RCE) | 0 | Gap |" in markdown.output
    report = runner.invoke(cli, ["coverage", "--format", "json"])
    assert report.exit_code == 0, report.output
    matrix = json.loads(report.output)
    assert matrix["total_scenarios"] == len(list(Path("scenarios").glob("*.yaml"))) - 1
    assert matrix["mapped_scenarios"] > 0
    assert len(matrix["categories"]) == 10
    assert "context-wrong-tenant" in matrix["categories"][5]["scenarios"]
