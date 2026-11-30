"""Tests for bench-audit: benchmark reproducibility & denominator integrity harness."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from click.testing import CliRunner

from arl.bench_audit import (
    AuditBundle,
    audit_manifest,
    audit_run,
    bench_audit_command,
    bootstrap_mean_ci,
    paired_bootstrap_diff,
    parse_eval_jsonl,
    render_markdown_report,
    write_csv_report,
    write_json_report,
)
from arl.cli import cli

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = REPO_ROOT / "benchmarks" / "audit_fixtures"


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_longmemeval_schema_detection_and_denominator_inflation(tmp_path: Path) -> None:
    rows: list[dict[str, object]] = [
        {
            "question_id": f"q-{i}",
            "question_type": "temporal-reasoning",
            "autoeval_label": True,
            "status": "ok",
            "prompt_tokens": 1000,
            "completion_tokens": 100,
            "latency_ms": 500.0,
            "cost_usd": 0.002,
        }
        for i in range(8)
    ] + [
        {
            "question_id": "q-err-1",
            "question_type": "temporal-reasoning",
            "autoeval_label": None,
            "status": "timeout",
            "error": "request_timeout",
            "prompt_tokens": 1000,
            "completion_tokens": 0,
            "latency_ms": 15000.0,
            "cost_usd": 0.001,
        }
    ]
    path = _write_jsonl(tmp_path / "lme.jsonl", rows)
    report = audit_run(
        path,
        dataset="LongMemEval-S",
        pinned_commit="abc12345",
        expected_total=12,
        claimed_score=1.0,
    )
    assert report.schema_type == "longmemeval"
    assert report.observed_unique == 9
    assert report.scored_count == 8
    assert report.passed_count == 8
    assert report.errored_count == 1
    assert report.dropped_count == 3
    assert report.reported_denominator_score == 1.0
    assert abs(report.reproduced_score - (8 / 12)) < 1e-5
    assert report.denominator_inflation_pp > 30.0
    assert report.verdict == "INTEGRITY_FAILURE"
    assert any(flag.startswith("DROPPED_SAMPLES(3)") for flag in report.integrity_flags)
    assert any(flag.startswith("ERRORED_SAMPLES_EXCLUDED(1)") for flag in report.integrity_flags)


def test_locomo_schema_maps_numeric_categories_and_verifies_within_ci(tmp_path: Path) -> None:
    rows: list[dict[str, object]] = []
    for i in range(20):
        cat = (i % 5) + 1
        passed = i < 15
        rows.append(
            {
                "qa_id": f"loc-{i}",
                "conv_id": f"c-{i // 5}",
                "category": cat,
                "f1": 0.85 if passed else 0.2,
                "correct": passed,
                "status": "ok",
                "tokens_in": 400,
                "tokens_out": 50,
                "latency_ms": 200.0,
            }
        )
    path = _write_jsonl(tmp_path / "locomo.jsonl", rows)
    report = audit_run(
        path,
        pinned_commit="deadbeef01",
        expected_total=20,
        claimed_score=0.75,
    )
    assert report.schema_type == "locomo"
    assert report.reproduced_score == 0.75
    assert report.denominator_inflation_pp == 0.0
    assert report.verdict == "VERIFIED"
    assert {c.category for c in report.categories} == {
        "single_hop",
        "temporal",
        "open_domain",
        "multi_hop",
        "adversarial",
    }
    assert report.cost_usd_per_passed_item is None


def test_generic_schema_catches_duplicates_and_malformed_lines(tmp_path: Path) -> None:
    p = tmp_path / "bad.jsonl"
    p.write_text(
        "\n".join(
            [
                json.dumps(
                    {"item_id": "a1", "category": "rag", "passed": True, "total_tokens": 500, "latency_ms": 100}
                ),
                json.dumps(
                    {"item_id": "a1", "category": "rag", "passed": False, "total_tokens": 500, "latency_ms": 100}
                ),
                "{not valid json",
                json.dumps({"category": "rag", "passed": True}),  # missing id
                json.dumps(
                    {"item_id": "a2", "category": "rag", "passed": False, "total_tokens": 400, "latency_ms": 120}
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    parsed = parse_eval_jsonl(p)
    assert parsed.detected_schema == "generic"
    assert parsed.duplicate_ids == ["a1"]
    assert parsed.malformed_lines == 2

    report = audit_run(p, expected_total=2)
    assert report.verdict == "INTEGRITY_FAILURE"
    assert report.duplicate_count == 1
    assert report.malformed_lines == 2
    assert "COMMIT_UNPINNED" in report.integrity_flags


def test_exact_tokens_latency_and_cost_per_passed_item(tmp_path: Path) -> None:
    rows: list[dict[str, object]] = [
        {"item_id": "1", "passed": True, "total_tokens": 1000, "latency_ms": 200.0, "cost_usd": 0.01},
        {"item_id": "2", "passed": True, "total_tokens": 2000, "latency_ms": 400.0, "cost_usd": 0.02},
        {"item_id": "3", "passed": False, "total_tokens": 3000, "latency_ms": 600.0, "cost_usd": 0.03},
    ]
    path = _write_jsonl(tmp_path / "eff.jsonl", rows)
    report = audit_run(path, pinned_commit="12345678", expected_total=3)
    assert report.passed_count == 2
    assert report.total_tokens == 6000
    assert report.tokens_per_passed_item == 3000.0
    assert report.latency_ms_per_passed_item == 600.0
    assert report.p50_latency_ms == 400.0
    assert report.cost_usd_per_passed_item == 0.03


def test_paired_bootstrap_detects_statistically_significant_gain() -> None:
    base = [1.0] * 15 + [0.0] * 25
    repro = [1.0] * 15 + [1.0] * 15 + [0.0] * 10
    stats = paired_bootstrap_diff(base, repro, n_resamples=2000, seed=42)
    assert stats.aligned_n == 40
    assert stats.both_pass == 15
    assert stats.repro_only_pass == 15
    assert stats.baseline_only_pass == 0
    assert stats.both_fail == 10
    assert stats.delta_pp == 37.5
    assert stats.ci_low_pp > 0.0
    assert stats.significant_at_95 is True
    assert stats.p_value < 0.01


def test_paired_bootstrap_is_deterministic_with_fixed_seed() -> None:
    base = [1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0] * 4
    repro = [1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0] * 4
    s1 = paired_bootstrap_diff(base, repro, n_resamples=1000, seed=7)
    s2 = paired_bootstrap_diff(base, repro, n_resamples=1000, seed=7)
    assert s1 == s2


def test_single_run_bootstrap_ci_bounds_mean() -> None:
    values = [1.0] * 30 + [0.0] * 10
    ci = bootstrap_mean_ci(values, n_resamples=1000, seed=42)
    assert ci is not None
    assert ci[0] < 0.75 < ci[1]
    assert bootstrap_mean_ci([], n_resamples=100, seed=42) is None


def test_paired_run_audit_flags_drift_when_significant(tmp_path: Path) -> None:
    base_rows: list[dict[str, object]] = [
        {"item_id": f"i-{i}", "category": "c1", "passed": i < 20, "total_tokens": 500, "latency_ms": 100.0}
        for i in range(40)
    ]
    repro_rows: list[dict[str, object]] = [
        {"item_id": f"i-{i}", "category": "c1", "passed": i < 34, "total_tokens": 500, "latency_ms": 100.0}
        for i in range(40)
    ]
    base_p = _write_jsonl(tmp_path / "base.jsonl", base_rows)
    repro_p = _write_jsonl(tmp_path / "repro.jsonl", repro_rows)
    report = audit_run(repro_p, baseline_path=base_p, pinned_commit="f00ba712")
    assert report.verdict == "DRIFT_DETECTED"
    assert report.paired_stats is not None
    assert report.paired_stats.significant_at_95 is True
    assert "PAIRED_DRIFT_SIGNIFICANT" in report.integrity_flags


def test_manifest_audit_and_emitters_on_bundled_fixtures(tmp_path: Path) -> None:
    bundle = audit_manifest(FIXTURES_DIR / "manifest.json", n_resamples=1000, seed=42)
    assert isinstance(bundle, AuditBundle)
    assert len(bundle.audits) == 3

    by_label = {a.run_label: a for a in bundle.audits}
    assert by_label["longmemeval_s_v04"].verdict == "INTEGRITY_FAILURE"
    assert by_label["longmemeval_s_v04"].dropped_count == 4
    assert by_label["longmemeval_s_v04"].errored_count == 4
    assert by_label["locomo_conv10_v12"].verdict == "VERIFIED"
    assert by_label["rag_memory_v2_vs_v1"].paired_stats is not None
    assert by_label["rag_memory_v2_vs_v1"].paired_stats.significant_at_95 is True

    md = render_markdown_report(bundle)
    assert "Benchmark Reproducibility Diff Report" in md
    assert "longmemeval_s_v04" in md
    assert "locomo_conv10_v12" in md

    csv_path = tmp_path / "audit.csv"
    json_path = tmp_path / "audit.json"
    write_csv_report(bundle, csv_path)
    write_json_report(bundle, json_path)

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 3
    loaded_json = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(loaded_json["audits"]) == 3


def test_arl_cli_bench_audit_subcommand_and_fail_on_issue(tmp_path: Path) -> None:
    runner = CliRunner()
    out_md = tmp_path / "diff.md"
    out_csv = tmp_path / "diff.csv"
    out_json = tmp_path / "diff.json"

    res = runner.invoke(
        cli,
        [
            "bench-audit",
            "--manifest",
            str(FIXTURES_DIR / "manifest.json"),
            "--resamples",
            "500",
            "--out-md",
            str(out_md),
            "--out-csv",
            str(out_csv),
            "--out-json",
            str(out_json),
        ],
    )
    assert res.exit_code == 0, res.output
    assert out_md.is_file()
    assert out_csv.is_file()
    assert out_json.is_file()

    res_fail = runner.invoke(
        bench_audit_command,
        [
            str(FIXTURES_DIR / "longmemeval_s_repro.jsonl"),
            "--expected-count",
            "60",
            "--claimed-score",
            "0.8167",
            "--commit",
            "4f8c2a19e3b7",
            "--fail-on-issue",
        ],
    )
    assert res_fail.exit_code == 1
    assert "INTEGRITY_FAILURE" in res_fail.output


def test_standalone_bench_audit_passes_clean_verified_run() -> None:
    runner = CliRunner()
    res = runner.invoke(
        bench_audit_command,
        [
            str(FIXTURES_DIR / "locomo_10_repro.jsonl"),
            "--expected-count",
            "50",
            "--claimed-score",
            "0.76",
            "--commit",
            "9a31d0c85f2e",
            "--fail-on-issue",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "VERIFIED" in res.output


def test_embedded_meta_header_line_is_honored(tmp_path: Path) -> None:
    p = tmp_path / "with_meta.jsonl"
    p.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "_meta": {
                            "run_label": "pinned_run",
                            "dataset": "CustomMem",
                            "commit": "abcdef1234",
                            "expected_total": 2,
                            "claimed_score": 0.5,
                        }
                    }
                ),
                json.dumps({"item_id": "1", "passed": True, "total_tokens": 100, "latency_ms": 50}),
                json.dumps({"item_id": "2", "passed": False, "total_tokens": 100, "latency_ms": 60}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    report = audit_run(p)
    assert report.run_label == "pinned_run"
    assert report.dataset == "CustomMem"
    assert report.pinned_commit == "abcdef1234"
    assert report.verdict == "VERIFIED"
