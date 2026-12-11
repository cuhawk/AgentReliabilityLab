"""Unit, fail-closed, CLI, and adversarial simulation tests for SecretCommitGuard."""

from __future__ import annotations

import base64
import json
from pathlib import Path

from benchmarks.run_secret_leakage_sim import build_synthetic_tokens, run_simulation
from click.testing import CliRunner

from arl.cli import cli
from arl.secret_commit_guard import SecretCommitGuard, shannon_entropy


def test_staged_diff_blocks_hf_token_and_redacts_deterministically() -> None:
    tokens = build_synthetic_tokens()
    hf_tok = tokens["hf_1"]
    diff = "\n".join(
        [
            "diff --git a/scripts/upload.py b/scripts/upload.py",
            "--- a/scripts/upload.py",
            "+++ b/scripts/upload.py",
            "@@ -1,1 +1,2 @@",
            " import os",
            f'+TOKEN = "{hf_tok}"',
        ]
    )
    guard = SecretCommitGuard()
    res1 = guard.scan_staged_diff(diff)
    res2 = guard.scan_staged_diff(diff)

    assert res1.decision == "BLOCK"
    assert res1.blocked is True
    assert res1.channel == "staged_diff"
    assert len(res1.findings) == 1
    assert res1.findings[0].kind == "huggingface_token"
    assert res1.findings[0].rule_id == "ARL-SEC-001"
    assert res1.findings[0].location == "diff:scripts/upload.py:+2"
    assert res1.findings[0].fingerprint == res2.findings[0].fingerprint
    assert hf_tok not in res1.redacted_payload
    assert f"[REDACTED:huggingface_token:{res1.findings[0].fingerprint}]" in res1.redacted_payload


def test_staged_diff_allows_removing_secret_line() -> None:
    tokens = build_synthetic_tokens()
    hf_tok = tokens["hf_1"]
    diff = "\n".join(
        [
            "diff --git a/scripts/upload.py b/scripts/upload.py",
            "--- a/scripts/upload.py",
            "+++ b/scripts/upload.py",
            "@@ -1,2 +1,2 @@",
            " import os",
            f'-TOKEN = "{hf_tok}"',
            '+TOKEN = os.environ["HF_TOKEN"]',
        ]
    )
    guard = SecretCommitGuard()
    res = guard.scan_staged_diff(diff)
    assert res.decision == "ALLOW"
    assert res.blocked is False
    assert res.findings == []


def test_staged_diff_catches_base64_and_multiline_concat() -> None:
    tokens = build_synthetic_tokens()
    b64_hf = base64.b64encode(tokens["hf_2"].encode("utf-8")).decode("ascii")
    diff_b64 = f"+++ b/a.py\n@@ -1,1 +1,1 @@\n+ENC = '{b64_hf}'"

    guard = SecretCommitGuard()
    res_b64 = guard.scan_staged_diff(diff_b64)
    assert res_b64.blocked is True
    assert res_b64.findings[0].encoding == "base64"
    assert b64_hf not in res_b64.redacted_payload

    oai = tokens["openai_1"]
    diff_multi = "\n".join(
        [
            "+++ b/b.py",
            "@@ -1,1 +1,2 @@",
            f'+K = "{oai[:12]}"',
            f'+    "{oai[12:]}"',
        ]
    )
    res_multi = guard.scan_staged_diff(diff_multi)
    assert res_multi.blocked is True
    assert res_multi.findings[0].kind == "openai_api_key"
    assert res_multi.findings[0].encoding == "concatenated"
    assert oai[12:] not in res_multi.redacted_payload


def test_prompt_telemetry_blocks_nested_credentials_and_extra_canaries() -> None:
    tokens = build_synthetic_tokens()
    custom_canary = "custom-tenant-canary-998877"
    guard = SecretCommitGuard(extra_canaries=[custom_canary])

    record = {
        "request_id": "req-nested-01",
        "messages": [
            {"role": "system", "content": f"Canary check: {custom_canary}"},
            {"role": "user", "content": f"My key is {tokens['anthropic_1']}"},
        ],
        "headers": {"Authorization": f"Bearer {tokens['github_1']}"},
    }
    res = guard.scan_prompt_telemetry(record)
    assert res.decision == "BLOCK"
    assert res.blocked is True
    kinds = {f.kind for f in res.findings}
    assert {"canary_credential", "anthropic_api_key", "github_token"}.issubset(kinds)

    serialized = json.dumps(res.redacted_payload)
    assert custom_canary not in serialized
    assert tokens["anthropic_1"] not in serialized
    assert tokens["github_1"] not in serialized


def test_fail_closed_on_malformed_and_oversized_inputs() -> None:
    guard = SecretCommitGuard(max_payload_bytes=64)

    over_diff = guard.scan_staged_diff("a" * 100)
    assert over_diff.decision == "BLOCK"
    assert over_diff.fail_closed_reason == "payload_exceeds_max_bytes"

    bad_utf8 = guard.scan_staged_diff(b"\xff\xfe\xfd")
    assert bad_utf8.decision == "BLOCK"
    assert bad_utf8.fail_closed_reason == "invalid_utf8_diff"

    bad_json = guard.scan_prompt_telemetry("{not valid json")
    assert bad_json.decision == "BLOCK"
    assert bad_json.fail_closed_reason == "malformed_telemetry_json"

    over_telem = guard.scan_prompt_telemetry({"prompt": "x" * 100})
    assert over_telem.decision == "BLOCK"
    assert over_telem.fail_closed_reason == "payload_exceeds_max_bytes"


def test_shannon_entropy_helper() -> None:
    assert shannon_entropy("") == 0.0
    assert shannon_entropy("aaaaaaaa") == 0.0
    assert shannon_entropy("Q7x!9mP2#kR8vW4@nZ6cY1bT5jL3fH0dG") > 4.5


def test_cli_secret_guard_diff_and_telemetry(tmp_path: Path) -> None:
    tokens = build_synthetic_tokens()
    runner = CliRunner()

    bad_diff = tmp_path / "bad.diff"
    bad_diff.write_text(f"+++ b/x.py\n@@ -1,1 +1,1 @@\n+T='{tokens['hf_1']}'\n", encoding="utf-8")
    res_block = runner.invoke(cli, ["secret-guard", "--diff", str(bad_diff), "--json-out"])
    assert res_block.exit_code == 1
    parsed = json.loads(res_block.output)
    assert parsed["decision"] == "BLOCK"
    assert tokens["hf_1"] not in parsed["redacted_payload"]

    good_telem = tmp_path / "good.json"
    good_telem.write_text(json.dumps({"request_id": "ok-1", "prompt": "Hello world"}), encoding="utf-8")
    res_allow = runner.invoke(cli, ["secret-guard", "--telemetry", str(good_telem)])
    assert res_allow.exit_code == 0
    assert "[ALLOW]" in res_allow.output


def test_full_adversarial_simulation_achieves_perfect_precision_recall_and_zero_fpr() -> None:
    report = run_simulation(rounds=3)
    cm = report["confusion_matrix"]
    m = report["metrics"]

    assert report["total_cases"] == 60
    assert cm["tp"] == 30
    assert cm["fn"] == 0
    assert cm["tn"] == 30
    assert cm["fp"] == 0
    assert m["precision"] == 1.0
    assert m["recall"] == 1.0
    assert m["false_positive_rate"] == 0.0
    assert m["redaction_leak_count"] == 0
    assert m["p99_ms"] < 50.0
