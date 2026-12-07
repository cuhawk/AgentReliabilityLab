"""Compare the consistency and trial outcomes in two ARL JSON reports."""

from __future__ import annotations

import re
from collections import defaultdict
from fractions import Fraction
from html import escape
from typing import Literal

from pydantic import BaseModel, Field, FiniteFloat

_CONSISTENCY = re.compile(r"pass([@^])([1-9][0-9]*)")
_LATENCY = ("p50_latency_ms", "p95_latency_ms")


class ReportMetric(BaseModel):
    value: FiniteFloat | None


class ReportTrial(BaseModel):
    scenario_id: str = Field(min_length=1)
    trial: int = Field(default=1, ge=1)
    category: str = Field(min_length=1)
    status: Literal["pass", "fail"]


class RunReport(BaseModel):
    """Fields consumed from report.json. Other report fields may evolve independently."""

    run_id: str = ""
    metrics: dict[str, ReportMetric] = Field(default_factory=dict)
    scenarios: list[ReportTrial] = Field(min_length=1)


class MetricDelta(BaseModel):
    baseline: float | None
    candidate: float | None
    delta: float | None


class CategoryDiff(BaseModel):
    matched: int = 0
    newly_failing: list[str] = Field(default_factory=list)
    newly_passing: list[str] = Field(default_factory=list)
    regressed: list[str] = Field(default_factory=list)
    improved: list[str] = Field(default_factory=list)


class RunDiff(BaseModel):
    baseline_run_id: str
    candidate_run_id: str
    verdict: Literal["pass", "regression"]
    metrics: dict[str, MetricDelta]
    comparable_workload: bool
    regressed_metrics: list[str]
    newly_failing: list[str]
    newly_passing: list[str]
    added_scenarios: list[str]
    removed_scenarios: list[str]
    categories: dict[str, CategoryDiff]


def _group_trials(report: RunReport) -> dict[str, list[ReportTrial]]:
    groups: dict[str, list[ReportTrial]] = defaultdict(list)
    seen: set[tuple[str, int]] = set()
    for trial in report.scenarios:
        key = (trial.scenario_id, trial.trial)
        group = groups[trial.scenario_id]
        if key in seen:
            raise ValueError(f"run {report.run_id!r}: duplicate trial {trial.trial} for {trial.scenario_id!r}")
        if group and group[0].category != trial.category:
            raise ValueError(f"run {report.run_id!r}: inconsistent categories for {trial.scenario_id!r}")
        seen.add(key)
        group.append(trial)
    return groups


def _metric_deltas(baseline: RunReport, candidate: RunReport) -> dict[str, MetricDelta]:
    consistency = []
    for name in baseline.metrics.keys() | candidate.metrics.keys():
        if match := _CONSISTENCY.fullmatch(name):
            consistency.append((int(match[2]), match[1], name))

    deltas = {}
    for name in [*(name for _, _, name in sorted(consistency)), *_LATENCY]:
        base = baseline.metrics.get(name)
        cand = candidate.metrics.get(name)
        before = base.value if base is not None else None
        after = cand.value if cand is not None else None
        delta = after - before if before is not None and after is not None else None
        deltas[name] = MetricDelta(baseline=before, candidate=after, delta=delta)
    return deltas


def compare_runs(baseline: RunReport, candidate: RunReport) -> RunDiff:
    before = _group_trials(baseline)
    after = _group_trials(candidate)
    added = sorted(after.keys() - before.keys())
    removed = sorted(before.keys() - after.keys())
    comparable = not added and not removed

    categories: dict[str, CategoryDiff] = {}
    newly_failing = []
    newly_passing = []
    for scenario_id in sorted(before.keys() & after.keys()):
        base_trials, cand_trials = before[scenario_id], after[scenario_id]
        comparable = comparable and len(base_trials) == len(cand_trials)
        category = categories.setdefault(cand_trials[0].category, CategoryDiff())
        category.matched += 1
        base_rate = Fraction(sum(trial.status == "pass" for trial in base_trials), len(base_trials))
        cand_rate = Fraction(sum(trial.status == "pass" for trial in cand_trials), len(cand_trials))
        if cand_rate < base_rate:
            category.regressed.append(scenario_id)
            if base_rate == 1:
                category.newly_failing.append(scenario_id)
                newly_failing.append(scenario_id)
        elif cand_rate > base_rate:
            category.improved.append(scenario_id)
            if cand_rate == 1:
                category.newly_passing.append(scenario_id)
                newly_passing.append(scenario_id)

    metrics = _metric_deltas(baseline, candidate)
    regressed_metrics = [
        name for name, row in metrics.items()
        if comparable and name not in _LATENCY and row.delta is not None and row.delta < 0
    ]
    has_regression = bool(removed or regressed_metrics) or any(row.regressed for row in categories.values())
    return RunDiff(
        baseline_run_id=baseline.run_id,
        candidate_run_id=candidate.run_id,
        verdict="regression" if has_regression else "pass",
        metrics=metrics,
        comparable_workload=comparable,
        regressed_metrics=regressed_metrics,
        newly_failing=newly_failing,
        newly_passing=newly_passing,
        added_scenarios=added,
        removed_scenarios=removed,
        categories=dict(sorted(categories.items())),
    )


def _cell(value: str) -> str:
    value = escape(value).replace("|", "&#124;").replace("\n", " ").replace("\r", " ")
    return re.sub(r"([\\`*_[\]~])", r"\\\1", value)


def _ids(values: list[str]) -> str:
    return ", ".join(_cell(value) for value in values) or "—"


def render_markdown(diff: RunDiff) -> str:
    lines = [
        "# Run regression diff", "",
        f"**Baseline** {_cell(diff.baseline_run_id) or '—'}  ",
        f"**Candidate** {_cell(diff.candidate_run_id) or '—'}  ",
        f"**Verdict** {diff.verdict.upper()}", "",
        "| Metric | Baseline | Candidate | Δ (candidate - baseline) |",
        "|---|---:|---:|---:|",
    ]
    for name, row in diff.metrics.items():
        baseline = f"{row.baseline:.6g}" if row.baseline is not None else "n/a"
        candidate = f"{row.candidate:.6g}" if row.candidate is not None else "n/a"
        delta = f"{row.delta:+.6g}" if row.delta is not None else "n/a"
        lines.append(f"| {name} | {baseline} | {candidate} | {delta} |")
    if not diff.comparable_workload:
        lines.extend(["", "The scenario set or trial counts differ. Aggregate changes are informational."])
    lines.extend([
        "", f"- **Regressed consistency metrics** {_ids(diff.regressed_metrics)}",
        f"- **Newly failing** {_ids(diff.newly_failing)}",
        f"- **Newly passing** {_ids(diff.newly_passing)}",
        f"- **Added scenarios** {_ids(diff.added_scenarios)}",
        f"- **Removed scenarios** {_ids(diff.removed_scenarios)}", "",
        "## Scenario changes by category", "",
        "| Category | Matched | Regressed | Improved |",
        "|---|---:|---|---|",
    ])
    for category, changes in diff.categories.items():
        lines.append(
            f"| {_cell(category)} | {changes.matched} | {_ids(changes.regressed)} | {_ids(changes.improved)} |"
        )
    return "\n".join(lines)
