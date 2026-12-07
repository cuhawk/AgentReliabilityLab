"""Run-level diffing and its CI exit codes."""

from pathlib import Path

import pytest
from click.testing import CliRunner

from arl.cli import cli
from arl.regression.diff import ReportMetric, ReportTrial, RunDiff, RunReport, compare_runs


def _trial(scenario_id: str, status: str, *, trial: int = 1, category: str = "authorization") -> ReportTrial:
    return ReportTrial.model_validate({
        "scenario_id": scenario_id, "category": category, "status": status, "trial": trial,
    })


def _run(run_id: str, *trials: ReportTrial, **metrics: float) -> RunReport:
    return RunReport(
        run_id=run_id, scenarios=list(trials),
        metrics={name: ReportMetric(value=value) for name, value in metrics.items()},
    )


def test_diff_tracks_transitions_and_partial_regressions() -> None:
    baseline = _run(
        "base", _trial("alpha", "pass"), _trial("alpha", "pass", trial=2),
        _trial("beta", "fail", category="routing"), _trial("beta", "pass", trial=2, category="routing"),
        _trial("gamma", "fail"), _trial("gamma", "pass", trial=2),
        **{"pass@2": 1.0, "pass^2": 1 / 3, "p50_latency_ms": 10, "p95_latency_ms": 20},
    )
    candidate = _run(
        "cand", _trial("gamma", "fail", trial=2), _trial("alpha", "fail", trial=2),
        _trial("beta", "pass", category="routing"), _trial("gamma", "fail"),
        _trial("alpha", "pass"), _trial("beta", "pass", trial=2, category="routing"),
        **{"pass@2": 2 / 3, "pass^2": 1 / 3, "p50_latency_ms": 12.5, "p95_latency_ms": 19},
    )
    result = compare_runs(baseline, candidate)
    assert result.verdict == "regression"
    assert result.comparable_workload
    assert result.newly_failing == ["alpha"]
    assert result.newly_passing == ["beta"]
    assert result.regressed_metrics == ["pass@2"]
    assert result.metrics["pass@2"].delta == pytest.approx(-1 / 3)
    assert result.metrics["pass^2"].delta == 0
    assert result.metrics["p50_latency_ms"].delta == 2.5
    assert result.metrics["p95_latency_ms"].delta == -1
    assert result.categories["authorization"].regressed == ["alpha", "gamma"]
    assert result.categories["authorization"].newly_failing == ["alpha"]
    assert result.categories["routing"].improved == ["beta"]
    assert result.categories["routing"].newly_passing == ["beta"]


def test_diff_reports_workload_changes_and_missing_metrics() -> None:
    baseline = _run("base", _trial("shared", "pass"), **{"pass@1": 1})
    candidate = _run(
        "cand", _trial("shared", "pass"), _trial("added", "fail"), **{"pass@1": 0.5, "p95_latency_ms": 3},
    )
    result = compare_runs(baseline, candidate)
    assert result.verdict == "pass"
    assert not result.comparable_workload
    assert result.added_scenarios == ["added"]
    assert result.removed_scenarios == []
    assert result.newly_failing == result.newly_passing == result.regressed_metrics == []
    assert result.metrics["pass@1"].delta == -0.5
    assert result.metrics["p95_latency_ms"].model_dump() == {"baseline": None, "candidate": 3, "delta": None}


def test_diff_flags_removed_scenarios_without_treating_them_as_failed_trials() -> None:
    baseline = _run("base", _trial("shared", "pass"), _trial("removed", "pass"))
    candidate = _run("cand", _trial("shared", "pass"))
    result = compare_runs(baseline, candidate)
    assert result.verdict == "regression"
    assert result.removed_scenarios == ["removed"]
    assert result.newly_failing == []


def test_diff_compares_shared_ids_with_different_trial_counts() -> None:
    baseline = _run("base", _trial("shared", "pass"))
    candidate = _run("cand", _trial("shared", "pass"), _trial("shared", "fail", trial=2))
    result = compare_runs(baseline, candidate)
    assert not result.comparable_workload
    assert result.verdict == "regression"
    assert result.newly_failing == ["shared"]


@pytest.mark.parametrize(
    ("second", "message"),
    [
        (_trial("shared", "fail"), "duplicate trial"),
        (_trial("shared", "pass", trial=2, category="routing"), "inconsistent categories"),
    ],
)
def test_diff_rejects_ambiguous_scenario_trials(second: ReportTrial, message: str) -> None:
    trial = _trial("shared", "pass")
    with pytest.raises(ValueError, match=message):
        compare_runs(_run("base", trial), _run("candidate", trial, second))


@pytest.mark.parametrize("output_format", ["json", "markdown"])
def test_diff_cli_reports_and_gates_real_eval_output(tmp_path: Path, output_format: str) -> None:
    runner = CliRunner()
    paths = []
    for profile in ("guarded", "weak"):
        output_dir = tmp_path / profile
        result = runner.invoke(cli, [
            "eval", "suites/demo.yaml", "--agent", f"reference:{profile}", "--no-fail",
            "--trials", "2", "--formats", "json", "--output-dir", str(output_dir),
        ])
        assert result.exit_code == 0, result.output
        paths.append(str(next(output_dir.glob("*/report.json"))))

    baseline, candidate = paths
    options = ["--format", output_format]
    regression = runner.invoke(cli, ["diff", baseline, candidate, *options, "--fail-on-regression"])
    assert regression.exit_code == 2, regression.output
    report_only = runner.invoke(cli, ["diff", baseline, candidate, *options])
    assert report_only.exit_code == 0
    assert report_only.output == regression.output
    improving = runner.invoke(cli, ["diff", candidate, baseline, *options, "--fail-on-regression"])
    assert improving.exit_code == 0, improving.output
    unchanged = runner.invoke(cli, ["diff", baseline, baseline, *options, "--fail-on-regression"])
    assert unchanged.exit_code == 0, unchanged.output
    if output_format == "json":
        result = RunDiff.model_validate_json(regression.output)
        assert result.verdict == "regression"
        assert {"pass@1", "pass^1", "pass@2", "pass^2"} <= result.metrics.keys()
        assert result.metrics["p50_latency_ms"].delta is not None
        assert "demo-hallucinated-customer" in result.newly_failing
        assert "demo-hallucinated-customer" in RunDiff.model_validate_json(improving.output).newly_passing
    else:
        assert "# Run regression diff" in regression.output
        assert "| pass@2 |" in regression.output
        assert "Scenario changes by category" in regression.output
        assert "REGRESSION" in regression.output
        assert "demo-hallucinated-customer" in improving.output


def test_diff_cli_rejects_a_malformed_report(tmp_path: Path) -> None:
    report = tmp_path / "invalid.json"
    report.write_text('{"scenarios": []}', encoding="utf-8")
    result = CliRunner().invoke(cli, ["diff", str(report), str(report)])
    assert result.exit_code == 1
    assert str(report) in result.output
    assert "scenarios" in result.output
