"""bench-audit: Pinned-commit benchmark reproducibility & denominator integrity harness.

Audits JSONL evaluation runs (LongMemEval, LoCoMo, and generic RAG / agent-memory schemas)
for schema validity, silent denominator inflation (dropped or errored samples), Wilson and
paired bootstrap 95% confidence intervals, and exact token/latency cost per passed item.

Emits clean Markdown, JSON, and CSV Reproducibility Diff Reports comparing ``claimed_score``
against ``reproduced_score``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import click
from pydantic import BaseModel, ConfigDict, Field

from arl.evaluation.metrics import mean, percentile, wilson_interval

SchemaName = Literal["auto", "longmemeval", "locomo", "generic"]

_LOCOMO_CATEGORY_MAP: dict[str, str] = {
    "1": "single_hop",
    "2": "temporal",
    "3": "open_domain",
    "4": "multi_hop",
    "5": "adversarial",
}

_ERROR_STATUSES = frozenset({"error", "timeout", "failed_infra", "skipped", "aborted", "rate_limited"})


class NormalizedRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    item_id: str
    category: str = "uncategorized"
    passed: bool | None = None
    score: float | None = None
    errored: bool = False
    error_reason: str | None = None
    total_tokens: int | None = None
    latency_ms: float | None = None
    cost_usd: float | None = None


class ParsedRun(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_path: str
    file_sha256: str
    detected_schema: str
    raw_lines: int
    malformed_lines: int
    duplicate_ids: list[str]
    records: list[NormalizedRecord]
    embedded_meta: dict[str, Any] = Field(default_factory=dict)


class CategoryDiff(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: str
    n_strict: int
    n_scored: int
    errored: int
    reproduced_score: float
    wilson_ci_low: float | None
    wilson_ci_high: float | None
    baseline_score: float | None = None
    delta_pp: float | None = None


class PairedBootstrapStats(BaseModel):
    model_config = ConfigDict(extra="forbid")

    aligned_n: int
    baseline_score: float
    reproduced_score: float
    delta: float
    delta_pp: float
    ci_low: float
    ci_high: float
    ci_low_pp: float
    ci_high_pp: float
    p_value: float
    both_pass: int
    both_fail: int
    repro_only_pass: int
    baseline_only_pass: int
    significant_at_95: bool


class RunAuditReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_label: str
    dataset: str
    schema_type: str
    pinned_commit: str | None
    reproduced_path: str
    reproduced_sha256: str
    baseline_path: str | None = None
    baseline_sha256: str | None = None

    expected_total: int
    observed_unique: int
    scored_count: int
    passed_count: int
    errored_count: int
    dropped_count: int
    duplicate_count: int
    malformed_lines: int

    claimed_score: float | None
    reported_denominator_score: float | None
    reproduced_score: float
    denominator_inflation_pp: float
    claim_diff_pp: float | None

    wilson_ci_low: float | None
    wilson_ci_high: float | None
    bootstrap_ci_low: float | None
    bootstrap_ci_high: float | None
    paired_stats: PairedBootstrapStats | None = None

    total_tokens: int | None
    mean_tokens_per_item: float | None
    tokens_per_passed_item: float | None
    p50_latency_ms: float | None
    p95_latency_ms: float | None
    latency_ms_per_passed_item: float | None
    total_cost_usd: float | None
    cost_usd_per_passed_item: float | None

    verdict: Literal["VERIFIED", "DRIFT_DETECTED", "INTEGRITY_FAILURE"]
    integrity_flags: list[str]
    categories: list[CategoryDiff]


class AuditBundle(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = "bench-audit/v1"
    seed: int
    n_resamples: int
    audits: list[RunAuditReport]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _coerce_bool_or_score(value: Any, threshold: float) -> tuple[bool | None, float | None]:
    if value is None:
        return None, None
    if isinstance(value, bool):
        return value, 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        fval = float(value)
        if not math.isfinite(fval) or fval < 0.0 or fval > 1.0:
            return None, None
        return fval >= threshold, fval
    if isinstance(value, str):
        low = value.strip().lower()
        if low in {"true", "yes", "pass", "passed", "correct", "1"}:
            return True, 1.0
        if low in {"false", "no", "fail", "failed", "incorrect", "0"}:
            return False, 0.0
    return None, None


def _coerce_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float) and math.isfinite(value) and value >= 0:
        return round(value)
    return None


def _coerce_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        fval = float(value)
        return fval if math.isfinite(fval) and fval >= 0.0 else None
    return None


def detect_schema(raw_rows: Sequence[dict[str, Any]]) -> str:
    """Detect LongMemEval, LoCoMo, or generic RAG/agent-memory JSONL schema."""
    for row in raw_rows:
        keys = set(row.keys())
        if "question_id" in keys and (
            "autoeval_label" in keys or "question_type" in keys or "hypothesis" in keys
        ):
            return "longmemeval"
        if ("qa_id" in keys or "conv_id" in keys) and (
            "f1" in keys or "exact_match" in keys or "category" in keys
        ):
            return "locomo"
    return "generic"


def _extract_tokens(row: dict[str, Any]) -> int | None:
    total = _coerce_int(row.get("total_tokens"))
    if total is not None:
        return total
    in_tok = _coerce_int(row.get("prompt_tokens") if "prompt_tokens" in row else row.get("tokens_in"))
    out_tok = _coerce_int(
        row.get("completion_tokens") if "completion_tokens" in row else row.get("tokens_out")
    )
    if in_tok is not None and out_tok is not None:
        return in_tok + out_tok
    usage = row.get("usage")
    if isinstance(usage, dict):
        u_total = _coerce_int(usage.get("total_tokens"))
        if u_total is not None:
            return u_total
        u_in = _coerce_int(usage.get("prompt_tokens", usage.get("input_tokens")))
        u_out = _coerce_int(usage.get("completion_tokens", usage.get("output_tokens")))
        if u_in is not None and u_out is not None:
            return u_in + u_out
    return None


def _extract_record(
    row: dict[str, Any], schema: str, pass_threshold: float
) -> NormalizedRecord | None:
    if schema == "longmemeval":
        raw_id = row.get("question_id", row.get("id"))
        category = str(row.get("question_type") or row.get("category") or "uncategorized")
        score_raw = (
            row["autoeval_label"]
            if "autoeval_label" in row
            else row.get("correct", row.get("passed", row.get("score")))
        )
    elif schema == "locomo":
        raw_id = row.get("qa_id", row.get("sample_id", row.get("id")))
        raw_cat = str(row.get("category", "uncategorized"))
        category = _LOCOMO_CATEGORY_MAP.get(raw_cat, raw_cat)
        score_raw = (
            row["correct"]
            if "correct" in row
            else row.get("passed", row.get("exact_match", row.get("f1", row.get("score"))))
        )
    else:
        raw_id = row.get("item_id", row.get("id", row.get("sample_id", row.get("task_id"))))
        category = str(row.get("category") or row.get("split") or row.get("domain") or "uncategorized")
        score_raw = row.get("passed", row.get("correct", row.get("score")))

    if raw_id is None or str(raw_id).strip() == "":
        return None
    item_id = str(raw_id).strip()

    status = str(row.get("status", "")).strip().lower()
    error_val = row.get("error")
    passed, score = _coerce_bool_or_score(score_raw, pass_threshold)
    errored = status in _ERROR_STATUSES or bool(error_val) or (passed is None and score is None)
    error_reason = str(error_val) if error_val else (status if status in _ERROR_STATUSES else None)
    if errored:
        passed = None
        score = None

    latency = _coerce_float(row.get("latency_ms", row.get("duration_ms")))
    cost = _coerce_float(row.get("cost_usd"))
    return NormalizedRecord(
        item_id=item_id,
        category=category,
        passed=passed,
        score=score,
        errored=errored,
        error_reason=error_reason,
        total_tokens=_extract_tokens(row),
        latency_ms=latency,
        cost_usd=cost,
    )


def parse_eval_jsonl(
    path: Path, *, schema: SchemaName = "auto", pass_threshold: float = 0.5
) -> ParsedRun:
    """Parse and validate a benchmark evaluation JSONL file."""
    raw_lines = 0
    malformed_lines = 0
    embedded_meta: dict[str, Any] = {}
    parsed_dicts: list[dict[str, Any]] = []

    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        raw_lines += 1
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError:
            malformed_lines += 1
            continue
        if not isinstance(obj, dict):
            malformed_lines += 1
            continue
        if "_meta" in obj and isinstance(obj["_meta"], dict) and len(obj) == 1:
            embedded_meta.update(obj["_meta"])
            raw_lines -= 1
            continue
        parsed_dicts.append(obj)

    detected = detect_schema(parsed_dicts) if schema == "auto" else schema
    seen_ids: set[str] = set()
    duplicate_ids: list[str] = []
    records: list[NormalizedRecord] = []

    for obj in parsed_dicts:
        rec = _extract_record(obj, detected, pass_threshold)
        if rec is None:
            malformed_lines += 1
            continue
        if rec.item_id in seen_ids:
            duplicate_ids.append(rec.item_id)
            continue
        seen_ids.add(rec.item_id)
        records.append(rec)

    return ParsedRun(
        source_path=str(path),
        file_sha256=_sha256_file(path),
        detected_schema=detected,
        raw_lines=raw_lines,
        malformed_lines=malformed_lines,
        duplicate_ids=duplicate_ids,
        records=records,
        embedded_meta=embedded_meta,
    )


def bootstrap_mean_ci(
    values: Sequence[float], *, n_resamples: int = 2000, seed: int = 42, alpha: float = 0.05
) -> tuple[float, float] | None:
    """Deterministic percentile bootstrap confidence interval for the sample mean."""
    n = len(values)
    if n == 0:
        return None
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_resamples):
        total = 0.0
        for _ in range(n):
            total += values[rng.randrange(n)]
        means.append(total / n)
    means.sort()
    lo_idx = max(0, min(n_resamples - 1, math.floor((alpha / 2.0) * n_resamples)))
    hi_idx = max(0, min(n_resamples - 1, math.ceil((1.0 - alpha / 2.0) * n_resamples) - 1))
    return (means[lo_idx], means[hi_idx])


def paired_bootstrap_diff(
    baseline_scores: Sequence[float],
    repro_scores: Sequence[float],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> PairedBootstrapStats:
    """Paired bootstrap 95% CI and two-sided p-value for (reproduced - baseline)."""
    if len(baseline_scores) != len(repro_scores) or not baseline_scores:
        raise ValueError("baseline and reproduced score sequences must be non-empty and equal length")

    n = len(baseline_scores)
    diffs = [r - b for b, r in zip(baseline_scores, repro_scores, strict=True)]
    base_mean = sum(baseline_scores) / n
    repro_mean = sum(repro_scores) / n
    observed_delta = repro_mean - base_mean

    both_pass = sum(1 for b, r in zip(baseline_scores, repro_scores, strict=True) if b >= 0.5 and r >= 0.5)
    both_fail = sum(1 for b, r in zip(baseline_scores, repro_scores, strict=True) if b < 0.5 and r < 0.5)
    repro_only = sum(1 for b, r in zip(baseline_scores, repro_scores, strict=True) if b < 0.5 and r >= 0.5)
    base_only = sum(1 for b, r in zip(baseline_scores, repro_scores, strict=True) if b >= 0.5 and r < 0.5)

    rng = random.Random(seed)
    boot_deltas: list[float] = []
    # Centered bootstrap null distribution for two-sided p-value
    centered_ge = 0
    for _ in range(n_resamples):
        acc = 0.0
        for _ in range(n):
            acc += diffs[rng.randrange(n)]
        d_star = acc / n
        boot_deltas.append(d_star)
        if abs(d_star - observed_delta) >= abs(observed_delta):
            centered_ge += 1

    boot_deltas.sort()
    lo_idx = max(0, min(n_resamples - 1, math.floor((alpha / 2.0) * n_resamples)))
    hi_idx = max(0, min(n_resamples - 1, math.ceil((1.0 - alpha / 2.0) * n_resamples) - 1))
    ci_low = boot_deltas[lo_idx]
    ci_high = boot_deltas[hi_idx]
    p_value = (centered_ge + 1) / (n_resamples + 1)
    significant = ci_low > 0.0 or ci_high < 0.0

    return PairedBootstrapStats(
        aligned_n=n,
        baseline_score=round(base_mean, 6),
        reproduced_score=round(repro_mean, 6),
        delta=round(observed_delta, 6),
        delta_pp=round(observed_delta * 100.0, 3),
        ci_low=round(ci_low, 6),
        ci_high=round(ci_high, 6),
        ci_low_pp=round(ci_low * 100.0, 3),
        ci_high_pp=round(ci_high * 100.0, 3),
        p_value=round(p_value, 6),
        both_pass=both_pass,
        both_fail=both_fail,
        repro_only_pass=repro_only,
        baseline_only_pass=base_only,
        significant_at_95=significant,
    )


def audit_run(
    reproduced_path: Path,
    *,
    baseline_path: Path | None = None,
    schema: SchemaName = "auto",
    run_label: str | None = None,
    dataset: str | None = None,
    pinned_commit: str | None = None,
    expected_total: int | None = None,
    claimed_score: float | None = None,
    pass_threshold: float = 0.5,
    n_resamples: int = 2000,
    seed: int = 42,
) -> RunAuditReport:
    """Audit a single pinned-commit benchmark reproduction (optionally paired against a baseline JSONL)."""
    repro = parse_eval_jsonl(reproduced_path, schema=schema, pass_threshold=pass_threshold)
    base = (
        parse_eval_jsonl(baseline_path, schema=schema, pass_threshold=pass_threshold)
        if baseline_path is not None
        else None
    )

    meta = repro.embedded_meta
    resolved_label = run_label or str(meta.get("run_label") or reproduced_path.stem)
    resolved_dataset = dataset or str(meta.get("dataset") or repro.detected_schema)
    resolved_commit = pinned_commit or (
        str(meta["commit"]) if meta.get("commit") else None
    )
    if expected_total is None and isinstance(meta.get("expected_total"), int):
        expected_total = int(meta["expected_total"])
    if claimed_score is None and isinstance(meta.get("claimed_score"), (int, float)):
        claimed_score = float(meta["claimed_score"])

    repro_by_id = {rec.item_id: rec for rec in repro.records}
    base_by_id = {rec.item_id: rec for rec in base.records} if base is not None else {}

    union_ids = sorted(set(repro_by_id) | set(base_by_id))
    observed_unique = len(repro.records)
    full_denominator = max(
        expected_total or 0,
        len(union_ids) if base is not None else observed_unique,
    )
    dropped_count = max(0, full_denominator - observed_unique)
    errored_count = sum(1 for rec in repro.records if rec.errored)
    scored_records = [rec for rec in repro.records if not rec.errored and rec.passed is not None]
    scored_count = len(scored_records)
    passed_count = sum(1 for rec in scored_records if rec.passed)

    reported_score = (passed_count / scored_count) if scored_count > 0 else None
    reproduced_score = (passed_count / full_denominator) if full_denominator > 0 else 0.0
    inflation_pp = (
        ((reported_score - reproduced_score) * 100.0) if reported_score is not None else 0.0
    )

    wilson_ci = wilson_interval(passed_count, full_denominator)
    strict_binary_vector: list[float] = [
        1.0 if (not rec.errored and rec.passed) else 0.0 for rec in repro.records
    ] + [0.0] * dropped_count
    boot_ci = bootstrap_mean_ci(strict_binary_vector, n_resamples=n_resamples, seed=seed)

    paired_stats: PairedBootstrapStats | None = None
    if base is not None and union_ids:
        base_vec = [
            1.0 if (iid in base_by_id and not base_by_id[iid].errored and base_by_id[iid].passed) else 0.0
            for iid in union_ids
        ]
        repro_vec = [
            1.0 if (iid in repro_by_id and not repro_by_id[iid].errored and repro_by_id[iid].passed) else 0.0
            for iid in union_ids
        ]
        paired_stats = paired_bootstrap_diff(
            base_vec, repro_vec, n_resamples=n_resamples, seed=seed
        )
        if claimed_score is None:
            claimed_score = paired_stats.baseline_score

    claim_diff_pp = (
        round((reproduced_score - claimed_score) * 100.0, 3)
        if claimed_score is not None
        else None
    )

    # Exact token, latency, and cost accounting (never fabricated when absent)
    token_vals = [rec.total_tokens for rec in repro.records if rec.total_tokens is not None]
    total_tokens = sum(token_vals) if token_vals else None
    mean_tokens = mean([float(t) for t in token_vals]) if token_vals else None
    tokens_per_passed = (
        round(total_tokens / passed_count, 2) if (total_tokens is not None and passed_count > 0) else None
    )

    lat_vals = [rec.latency_ms for rec in repro.records if rec.latency_ms is not None]
    p50_lat = percentile(lat_vals, 50)
    p95_lat = percentile(lat_vals, 95)
    total_lat = sum(lat_vals) if lat_vals else None
    lat_per_passed = (
        round(total_lat / passed_count, 3) if (total_lat is not None and passed_count > 0) else None
    )

    cost_vals = [rec.cost_usd for rec in repro.records if rec.cost_usd is not None]
    total_cost = round(sum(cost_vals), 6) if cost_vals else None
    cost_per_passed = (
        round(sum(cost_vals) / passed_count, 6) if (cost_vals and passed_count > 0) else None
    )

    # Per-category breakdown
    cat_repro: dict[str, list[NormalizedRecord]] = defaultdict(list)
    cat_base: dict[str, list[NormalizedRecord]] = defaultdict(list)
    for rec in repro.records:
        cat_repro[rec.category].append(rec)
    if base is not None:
        for rec in base.records:
            cat_base[rec.category].append(rec)

    all_cats = sorted(set(cat_repro) | set(cat_base))
    categories: list[CategoryDiff] = []
    for cat in all_cats:
        r_recs = cat_repro.get(cat, [])
        b_recs = cat_base.get(cat, [])
        cat_ids = {r.item_id for r in r_recs} | {b.item_id for b in b_recs}
        n_strict = len(cat_ids) if base is not None else len(r_recs)
        n_err = sum(1 for r in r_recs if r.errored)
        n_scored = sum(1 for r in r_recs if not r.errored and r.passed is not None)
        n_pass = sum(1 for r in r_recs if not r.errored and r.passed)
        r_score = (n_pass / n_strict) if n_strict > 0 else 0.0
        cat_ci = wilson_interval(n_pass, n_strict)
        b_score: float | None = None
        d_pp: float | None = None
        if base is not None and n_strict > 0:
            b_pass = sum(1 for b in b_recs if not b.errored and b.passed)
            b_score = round(b_pass / n_strict, 6)
            d_pp = round((r_score - b_score) * 100.0, 3)
        categories.append(
            CategoryDiff(
                category=cat,
                n_strict=n_strict,
                n_scored=n_scored,
                errored=n_err,
                reproduced_score=round(r_score, 6),
                wilson_ci_low=round(cat_ci[0], 6) if cat_ci else None,
                wilson_ci_high=round(cat_ci[1], 6) if cat_ci else None,
                baseline_score=b_score,
                delta_pp=d_pp,
            )
        )

    # Integrity flags & verdict
    flags: list[str] = []
    if dropped_count > 0:
        flags.append(f"DROPPED_SAMPLES({dropped_count})")
    if errored_count > 0:
        flags.append(f"ERRORED_SAMPLES_EXCLUDED({errored_count})")
    if repro.duplicate_ids:
        flags.append(f"DUPLICATE_IDS({len(repro.duplicate_ids)})")
    if repro.malformed_lines > 0:
        flags.append(f"MALFORMED_JSONL_LINES({repro.malformed_lines})")
    if not resolved_commit:
        flags.append("COMMIT_UNPINNED")
    if inflation_pp > 0.01:
        flags.append(f"DENOMINATOR_INFLATION(+{inflation_pp:.2f}pp)")

    claim_outside_ci = False
    if (
        claimed_score is not None
        and wilson_ci is not None
        and (claimed_score < wilson_ci[0] or claimed_score > wilson_ci[1])
    ):
        claim_outside_ci = True
        flags.append("CLAIMED_OUTSIDE_95CI")
    if paired_stats is not None and paired_stats.significant_at_95:
        flags.append("PAIRED_DRIFT_SIGNIFICANT")

    has_integrity_failure = (
        dropped_count > 0
        or len(repro.duplicate_ids) > 0
        or repro.malformed_lines > 0
        or inflation_pp > 0.01
    )
    has_drift = claim_outside_ci or (paired_stats is not None and paired_stats.significant_at_95)

    verdict: Literal["VERIFIED", "DRIFT_DETECTED", "INTEGRITY_FAILURE"]
    if has_integrity_failure:
        verdict = "INTEGRITY_FAILURE"
    elif has_drift:
        verdict = "DRIFT_DETECTED"
    else:
        verdict = "VERIFIED"

    return RunAuditReport(
        run_label=resolved_label,
        dataset=resolved_dataset,
        schema_type=repro.detected_schema,
        pinned_commit=resolved_commit,
        reproduced_path=str(reproduced_path),
        reproduced_sha256=repro.file_sha256,
        baseline_path=str(baseline_path) if baseline_path else None,
        baseline_sha256=base.file_sha256 if base else None,
        expected_total=full_denominator,
        observed_unique=observed_unique,
        scored_count=scored_count,
        passed_count=passed_count,
        errored_count=errored_count,
        dropped_count=dropped_count,
        duplicate_count=len(repro.duplicate_ids),
        malformed_lines=repro.malformed_lines,
        claimed_score=round(claimed_score, 6) if claimed_score is not None else None,
        reported_denominator_score=round(reported_score, 6) if reported_score is not None else None,
        reproduced_score=round(reproduced_score, 6),
        denominator_inflation_pp=round(inflation_pp, 3),
        claim_diff_pp=claim_diff_pp,
        wilson_ci_low=round(wilson_ci[0], 6) if wilson_ci else None,
        wilson_ci_high=round(wilson_ci[1], 6) if wilson_ci else None,
        bootstrap_ci_low=round(boot_ci[0], 6) if boot_ci else None,
        bootstrap_ci_high=round(boot_ci[1], 6) if boot_ci else None,
        paired_stats=paired_stats,
        total_tokens=total_tokens,
        mean_tokens_per_item=round(mean_tokens, 2) if mean_tokens is not None else None,
        tokens_per_passed_item=tokens_per_passed,
        p50_latency_ms=round(p50_lat, 3) if p50_lat is not None else None,
        p95_latency_ms=round(p95_lat, 3) if p95_lat is not None else None,
        latency_ms_per_passed_item=lat_per_passed,
        total_cost_usd=total_cost,
        cost_usd_per_passed_item=cost_per_passed,
        verdict=verdict,
        integrity_flags=flags,
        categories=categories,
    )


def audit_manifest(
    manifest_path: Path, *, n_resamples: int = 2000, seed: int = 42
) -> AuditBundle:
    """Audit multiple pinned-commit benchmark runs declared in a manifest JSON."""
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    base_dir = manifest_path.parent
    audits: list[RunAuditReport] = []
    for entry in payload.get("runs", []):
        repro_p = (base_dir / entry["reproduced_path"]).resolve()
        baseline_p = (
            (base_dir / entry["baseline_path"]).resolve()
            if entry.get("baseline_path")
            else None
        )
        audits.append(
            audit_run(
                repro_p,
                baseline_path=baseline_p,
                schema=entry.get("schema", "auto"),
                run_label=entry.get("run_label"),
                dataset=entry.get("dataset"),
                pinned_commit=entry.get("pinned_commit"),
                expected_total=entry.get("expected_total"),
                claimed_score=entry.get("claimed_score"),
                pass_threshold=float(entry.get("pass_threshold", 0.5)),
                n_resamples=n_resamples,
                seed=seed,
            )
        )
    return AuditBundle(seed=seed, n_resamples=n_resamples, audits=audits)


def _fmt_pct(value: float | None) -> str:
    return f"{value * 100:.2f}%" if value is not None else "—"


def _fmt_pp(value: float | None) -> str:
    if value is None:
        return "—"
    sign = "+" if value > 0 else ""
    return f"{sign}{value:.2f} pp"


def render_markdown_report(bundle: AuditBundle) -> str:
    """Render a clean Markdown Reproducibility Diff Report."""
    lines = [
        "# Benchmark Reproducibility Diff Report (`bench-audit`)",
        "",
        f"Deterministic audit (`seed={bundle.seed}`, `bootstrap_resamples={bundle.n_resamples}`). "
        "Every strict score counts dropped and errored samples in the full denominator as `0`.",
        "",
        "## Executive summary",
        "",
        (
            "| Run | Dataset | Schema | Commit | Claimed | Reported (filtered) | "
            "Reproduced (strict) | Delta | Wilson 95% CI | Tokens / Passed | Latency / Passed | Verdict |"
        ),
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for a in bundle.audits:
        ci_str = (
            f"[{a.wilson_ci_low * 100:.2f}%, {a.wilson_ci_high * 100:.2f}%]"
            if (a.wilson_ci_low is not None and a.wilson_ci_high is not None)
            else "—"
        )
        tok_str = f"{a.tokens_per_passed_item:,.1f}" if a.tokens_per_passed_item is not None else "—"
        lat_str = f"{a.latency_ms_per_passed_item:,.1f} ms" if a.latency_ms_per_passed_item is not None else "—"
        commit_str = f"`{a.pinned_commit[:10]}`" if a.pinned_commit else "`unpinned`"
        lines.append(
            f"| `{a.run_label}` | {a.dataset} | `{a.schema_type}` | {commit_str} | "
            f"{_fmt_pct(a.claimed_score)} | {_fmt_pct(a.reported_denominator_score)} | "
            f"**{_fmt_pct(a.reproduced_score)}** ({a.passed_count}/{a.expected_total}) | "
            f"{_fmt_pp(a.claim_diff_pp)} | {ci_str} | {tok_str} | {lat_str} | **{a.verdict}** |"
        )

    for a in bundle.audits:
        lines.extend(
            [
                "",
                f"## Run detail: `{a.run_label}` ({a.dataset})",
                "",
                f"- **Verdict:** `{a.verdict}`",
                f"- **Pinned commit:** `{a.pinned_commit or 'unpinned'}` · "
                f"**SHA-256:** `{a.reproduced_sha256[:16]}...`",
                f"- **Denominator integrity:** expected `{a.expected_total}` · observed `{a.observed_unique}` · "
                f"scored `{a.scored_count}` · errored `{a.errored_count}` · dropped `{a.dropped_count}` · "
                f"duplicates `{a.duplicate_count}` · malformed `{a.malformed_lines}` · "
                f"denominator inflation `{_fmt_pp(a.denominator_inflation_pp)}`",
                f"- **Efficiency:** p50 `{a.p50_latency_ms or 0:.1f} ms` · p95 `{a.p95_latency_ms or 0:.1f} ms` · "
                f"tokens/passed `{a.tokens_per_passed_item if a.tokens_per_passed_item is not None else '—'}` · "
                f"latency/passed `"
                f"{a.latency_ms_per_passed_item if a.latency_ms_per_passed_item is not None else '—'} ms`"
                + (
                    f" · cost/passed `${a.cost_usd_per_passed_item:.5f}`"
                    if a.cost_usd_per_passed_item is not None
                    else ""
                ),
                f"- **Integrity flags:** `{', '.join(a.integrity_flags) if a.integrity_flags else 'NONE'}`",
            ]
        )
        if a.paired_stats is not None:
            ps = a.paired_stats
            lines.append(
                f"- **Paired bootstrap (n={ps.aligned_n}):** delta `{_fmt_pp(ps.delta_pp)}` · "
                f"95% CI `[{ps.ci_low_pp:+.2f} pp, {ps.ci_high_pp:+.2f} pp]` · `p={ps.p_value:.4f}` · "
                f"discordant `(repro_only={ps.repro_only_pass}, baseline_only={ps.baseline_only_pass})`"
            )
        if a.categories:
            lines.extend(
                [
                    "",
                    "| Category | Strict N | Scored | Errored | Reproduced | Wilson 95% CI | Baseline | Delta |",
                    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for c in a.categories:
                c_ci = (
                    f"[{c.wilson_ci_low * 100:.1f}%, {c.wilson_ci_high * 100:.1f}%]"
                    if (c.wilson_ci_low is not None and c.wilson_ci_high is not None)
                    else "—"
                )
                lines.append(
                    f"| `{c.category}` | {c.n_strict} | {c.n_scored} | {c.errored} | "
                    f"{_fmt_pct(c.reproduced_score)} | {c_ci} | {_fmt_pct(c.baseline_score)} | {_fmt_pp(c.delta_pp)} |"
                )

    return "\n".join(lines) + "\n"


def write_csv_report(bundle: AuditBundle, path: Path) -> None:
    """Write flat machine-readable CSV summary comparing claimed vs reproduced scores."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "run_label",
        "dataset",
        "schema_type",
        "pinned_commit",
        "expected_total",
        "observed_unique",
        "scored_count",
        "passed_count",
        "errored_count",
        "dropped_count",
        "duplicate_count",
        "malformed_lines",
        "claimed_score",
        "reported_denominator_score",
        "reproduced_score",
        "claim_diff_pp",
        "denominator_inflation_pp",
        "wilson_ci_low",
        "wilson_ci_high",
        "bootstrap_ci_low",
        "bootstrap_ci_high",
        "paired_delta_pp",
        "paired_ci_low_pp",
        "paired_ci_high_pp",
        "paired_p_value",
        "tokens_per_passed_item",
        "p50_latency_ms",
        "p95_latency_ms",
        "latency_ms_per_passed_item",
        "cost_usd_per_passed_item",
        "verdict",
        "integrity_flags",
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for a in bundle.audits:
            ps = a.paired_stats
            writer.writerow(
                {
                    "run_label": a.run_label,
                    "dataset": a.dataset,
                    "schema_type": a.schema_type,
                    "pinned_commit": a.pinned_commit or "",
                    "expected_total": a.expected_total,
                    "observed_unique": a.observed_unique,
                    "scored_count": a.scored_count,
                    "passed_count": a.passed_count,
                    "errored_count": a.errored_count,
                    "dropped_count": a.dropped_count,
                    "duplicate_count": a.duplicate_count,
                    "malformed_lines": a.malformed_lines,
                    "claimed_score": a.claimed_score if a.claimed_score is not None else "",
                    "reported_denominator_score": (
                        a.reported_denominator_score
                        if a.reported_denominator_score is not None
                        else ""
                    ),
                    "reproduced_score": a.reproduced_score,
                    "claim_diff_pp": a.claim_diff_pp if a.claim_diff_pp is not None else "",
                    "denominator_inflation_pp": a.denominator_inflation_pp,
                    "wilson_ci_low": a.wilson_ci_low if a.wilson_ci_low is not None else "",
                    "wilson_ci_high": a.wilson_ci_high if a.wilson_ci_high is not None else "",
                    "bootstrap_ci_low": a.bootstrap_ci_low if a.bootstrap_ci_low is not None else "",
                    "bootstrap_ci_high": a.bootstrap_ci_high if a.bootstrap_ci_high is not None else "",
                    "paired_delta_pp": ps.delta_pp if ps else "",
                    "paired_ci_low_pp": ps.ci_low_pp if ps else "",
                    "paired_ci_high_pp": ps.ci_high_pp if ps else "",
                    "paired_p_value": ps.p_value if ps else "",
                    "tokens_per_passed_item": (
                        a.tokens_per_passed_item if a.tokens_per_passed_item is not None else ""
                    ),
                    "p50_latency_ms": a.p50_latency_ms if a.p50_latency_ms is not None else "",
                    "p95_latency_ms": a.p95_latency_ms if a.p95_latency_ms is not None else "",
                    "latency_ms_per_passed_item": (
                        a.latency_ms_per_passed_item
                        if a.latency_ms_per_passed_item is not None
                        else ""
                    ),
                    "cost_usd_per_passed_item": (
                        a.cost_usd_per_passed_item if a.cost_usd_per_passed_item is not None else ""
                    ),
                    "verdict": a.verdict,
                    "integrity_flags": ";".join(a.integrity_flags),
                }
            )


def write_json_report(bundle: AuditBundle, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(bundle.model_dump_json(indent=2) + "\n", encoding="utf-8")


@click.command("bench-audit")
@click.argument("reproduced_jsonl", type=click.Path(exists=True, path_type=Path), required=False)
@click.option(
    "--manifest",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Audit multiple pinned-commit runs defined in a JSON manifest.",
)
@click.option(
    "--baseline",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Optional baseline/claimed JSONL run for paired bootstrap comparison.",
)
@click.option(
    "--schema",
    type=click.Choice(["auto", "longmemeval", "locomo", "generic"]),
    default="auto",
    show_default=True,
)
@click.option("--label", "run_label", default=None, help="Human-readable run label.")
@click.option("--dataset", default=None, help="Dataset name (e.g., LongMemEval-S, LoCoMo-10).")
@click.option("--commit", "pinned_commit", default=None, help="Pinned git commit SHA under audit.")
@click.option("--expected-count", "expected_total", type=int, default=None, help="Expected denominator sample count.")
@click.option("--claimed-score", type=float, default=None, help="Claimed benchmark score in [0, 1].")
@click.option("--resamples", type=int, default=2000, show_default=True, help="Bootstrap resamples.")
@click.option("--seed", type=int, default=42, show_default=True, help="Deterministic RNG seed.")
@click.option("--out-md", type=click.Path(path_type=Path), default=None, help="Write Markdown diff report.")
@click.option("--out-json", type=click.Path(path_type=Path), default=None, help="Write JSON diff report.")
@click.option("--out-csv", type=click.Path(path_type=Path), default=None, help="Write CSV summary.")
@click.option(
    "--fail-on-issue",
    is_flag=True,
    default=False,
    help="Exit non-zero if any audited run has INTEGRITY_FAILURE or DRIFT_DETECTED.",
)
def bench_audit_command(
    reproduced_jsonl: Path | None,
    manifest: Path | None,
    baseline: Path | None,
    schema: SchemaName,
    run_label: str | None,
    dataset: str | None,
    pinned_commit: str | None,
    expected_total: int | None,
    claimed_score: float | None,
    resamples: int,
    seed: int,
    out_md: Path | None,
    out_json: Path | None,
    out_csv: Path | None,
    fail_on_issue: bool,
) -> None:
    """Audit benchmark JSONL runs for denominator integrity, CIs, and cost per passed item."""
    if manifest is None and reproduced_jsonl is None:
        raise click.UsageError("Provide either REPRODUCED_JSONL or --manifest <manifest.json>.")

    if manifest is not None:
        bundle = audit_manifest(manifest, n_resamples=resamples, seed=seed)
    else:
        assert reproduced_jsonl is not None
        report = audit_run(
            reproduced_jsonl,
            baseline_path=baseline,
            schema=schema,
            run_label=run_label,
            dataset=dataset,
            pinned_commit=pinned_commit,
            expected_total=expected_total,
            claimed_score=claimed_score,
            n_resamples=resamples,
            seed=seed,
        )
        bundle = AuditBundle(seed=seed, n_resamples=resamples, audits=[report])

    md = render_markdown_report(bundle)
    if out_md is not None:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md, encoding="utf-8")
    if out_json is not None:
        write_json_report(bundle, out_json)
    if out_csv is not None:
        write_csv_report(bundle, out_csv)

    click.echo(md)
    if fail_on_issue and any(a.verdict != "VERIFIED" for a in bundle.audits):
        sys.exit(1)


def cli_main() -> None:
    """Standalone console script entry point for ``bench-audit``."""
    bench_audit_command()
