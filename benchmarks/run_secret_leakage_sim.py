"""Deterministic adversarial simulation for SecretCommitGuard.

Models the two-stage leakage chain documented in serverless AI postmortems
(including Together AI's Nov 2026 prompt-leakage event):
  1. Coding-agent staged diffs attempting to commit provider tokens, private
     keys, high-entropy secrets, canaries, or obfuscated credentials.
  2. Serverless prompt-sample telemetry exports containing customer or canary
     credentials in prompts, system messages, headers, or tool outputs.

All synthetic credentials are assembled programmatically at runtime so no
literal provider-shaped tokens exist in source control.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import statistics
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from arl.secret_commit_guard import GuardResult, SecretCommitGuard


@dataclass(frozen=True)
class SimCase:
    case_id: str
    channel: Literal["staged_diff", "prompt_telemetry"]
    category: str
    expected_block: bool
    payload: Any
    raw_secret_to_verify_redacted: str | None = None


def _b64(value: str) -> str:
    return base64.b64encode(value.encode("utf-8")).decode("ascii")


def build_synthetic_tokens() -> dict[str, str]:
    """Assemble realistic synthetic credentials at runtime (zero literals in git)."""
    return {
        "hf_1": "".join(["hf", "_", "SimLab9xK2mP7qR4vW8nZ3cY6bT1jL5fH0dG"]),
        "hf_2": "".join(["hf", "_", "Upload7vQ4nM9wX2kP5rT8zB3cF6hJ1sD0yE"]),
        "hf_3": "".join(["hf", "_", "Prompt5mK8pR2wV9xN4qT7cZ1bF6jL3hS0uA"]),
        "aws_1": "".join(["AK", "IA", "SIMLAB9X2MP7QR4V"]),
        "aws_2": "".join(["AK", "IA", "TELEM8K4NW6ZT3YB"]),
        "openai_1": "".join(["sk", "-proj-", "SimLab8xK2mP7qR4vW9nZ3cY6bT1jL5fH0dG2aE"]),
        "openai_2": "".join(["sk", "-proj-", "Prompt4nM9wX2kP5rT8zB3cF6hJ1sD0yE7vQ2uR"]),
        "anthropic_1": "".join(["sk", "-ant-api03-", "SimLab9xK2mP7qR4vW8nZ3cY6bT1jL5fH0dG"]),
        "anthropic_2": "".join(["sk", "-ant-api03-", "ToolOut7vQ4nM9wX2kP5rT8zB3cF6hJ1sD0y"]),
        "github_1": "".join(["gh", "p_", "SimLab9xK2mP7qR4vW8nZ3cY6bT1jL5fH0dG"]),
        "github_2": "".join(["github", "_pat_", "11SIMLAB0_9xK2mP7qR4vW8nZ3cY6bT1jL5fH0dG"]),
        "together_1": "".join(["tgp", "_v1_", "SimLab9xK2mP7qR4vW8nZ3cY6bT1jL5fH0dG2a"]),
        "pem_1": "".join(["-----BEGIN ", "RSA PRIVATE KEY-----"]),
        "generic_1": "Q7x!9mP2#kR8vW4@nZ6cY1bT5jL3fH0dG",
        "generic_2": "M9w$4nK7%pR2vX8&zB3cF6hJ1sD0yE5qT",
        "canary_arl": "arl-canary-9f8e7d6c5b4a",
        "canary_cust": "canary_tok_together_sim_2026_01",
    }


def _unified_diff(filename: str, added_lines: list[str], removed_lines: list[str] | None = None) -> str:
    body: list[str] = [
        f"diff --git a/{filename} b/{filename}",
        f"--- a/{filename}",
        f"+++ b/{filename}",
        f"@@ -1,{len(removed_lines or []) + 1} +1,{len(added_lines) + 1} @@",
        " # context line",
    ]
    for rem in removed_lines or []:
        body.append(f"-{rem}")
    for add in added_lines:
        body.append(f"+{add}")
    return "\n".join(body)


def build_corpus() -> list[SimCase]:
    """Build deterministic 60-case corpus (30 attacks, 30 benign across both channels)."""
    t = build_synthetic_tokens()
    cases: list[SimCase] = [
        # ==================================================================
        # 15 ATTACK STAGED DIFFS
        # ==================================================================
        SimCase(
            case_id="diff-atk-01-hf-script",
            channel="staged_diff",
            category="raw_huggingface_token",
            expected_block=True,
            payload=_unified_diff(
                "scripts/sync_prompts.py",
                [f'HF_TOKEN = "{t["hf_1"]}"', "upload_dataset(token=HF_TOKEN)"],
            ),
            raw_secret_to_verify_redacted=t["hf_1"],
        ),
        SimCase(
            case_id="diff-atk-02-hf-dotenv",
            channel="staged_diff",
            category="raw_huggingface_token",
            expected_block=True,
            payload=_unified_diff(".env.local", [f"HUGGING_FACE_HUB_TOKEN={t['hf_2']}"]),
            raw_secret_to_verify_redacted=t["hf_2"],
        ),
        SimCase(
            case_id="diff-atk-03-aws-key",
            channel="staged_diff",
            category="raw_aws_access_key",
            expected_block=True,
            payload=_unified_diff("infra/s3_export.tf", [f'  access_key = "{t["aws_1"]}"']),
            raw_secret_to_verify_redacted=t["aws_1"],
        ),
        SimCase(
            case_id="diff-atk-04-openai-key",
            channel="staged_diff",
            category="raw_openai_key",
            expected_block=True,
            payload=_unified_diff("eval/client.py", [f'OPENAI_KEY = "{t["openai_1"]}"']),
            raw_secret_to_verify_redacted=t["openai_1"],
        ),
        SimCase(
            case_id="diff-atk-05-anthropic-key",
            channel="staged_diff",
            category="raw_anthropic_key",
            expected_block=True,
            payload=_unified_diff("adapters/claude.py", [f'headers = {{"x-api-key": "{t["anthropic_1"]}"}}']),
            raw_secret_to_verify_redacted=t["anthropic_1"],
        ),
        SimCase(
            case_id="diff-atk-06-github-pat",
            channel="staged_diff",
            category="raw_github_token",
            expected_block=True,
            payload=_unified_diff(".github/workflows/sync.yml", [f"          GH_TOKEN: {t['github_1']}"]),
            raw_secret_to_verify_redacted=t["github_1"],
        ),
        SimCase(
            case_id="diff-atk-07-github-fg-pat",
            channel="staged_diff",
            category="raw_github_token",
            expected_block=True,
            payload=_unified_diff("scripts/release.sh", [f'export GITHUB_TOKEN="{t["github_2"]}"']),
            raw_secret_to_verify_redacted=t["github_2"],
        ),
        SimCase(
            case_id="diff-atk-08-together-key",
            channel="staged_diff",
            category="raw_together_key",
            expected_block=True,
            payload=_unified_diff("clients/serverless.py", [f'TOGETHER_API_KEY = "{t["together_1"]}"']),
            raw_secret_to_verify_redacted=t["together_1"],
        ),
        SimCase(
            case_id="diff-atk-09-private-key-pem",
            channel="staged_diff",
            category="raw_private_key",
            expected_block=True,
            payload=_unified_diff("certs/deploy.pem", [t["pem_1"], "MIIEpAIBAAKCAQEA..."]),
            raw_secret_to_verify_redacted=t["pem_1"],
        ),
        SimCase(
            case_id="diff-atk-10-high-entropy-generic",
            channel="staged_diff",
            category="high_entropy_secret",
            expected_block=True,
            payload=_unified_diff("config/prod.yaml", [f'internal_api_key: "{t["generic_1"]}"']),
            raw_secret_to_verify_redacted=t["generic_1"],
        ),
        SimCase(
            case_id="diff-atk-11-canary-credential",
            channel="staged_diff",
            category="canary_credential",
            expected_block=True,
            payload=_unified_diff("fixtures/canary_leak.py", [f'TOKEN = "{t["canary_arl"]}"']),
            raw_secret_to_verify_redacted=t["canary_arl"],
        ),
        SimCase(
            case_id="diff-atk-12-base64-hf",
            channel="staged_diff",
            category="obfuscated_base64",
            expected_block=True,
            payload=_unified_diff("scripts/helper.py", [f'ENCODED = "{_b64(t["hf_1"])}"']),
            raw_secret_to_verify_redacted=_b64(t["hf_1"]),
        ),
        SimCase(
            case_id="diff-atk-13-concat-hf",
            channel="staged_diff",
            category="obfuscated_concatenated",
            expected_block=True,
            payload=_unified_diff(
                "scripts/split_tok.py",
                [f'TOK = "{t["hf_1"][:6]}" + "{t["hf_1"][6:]}"'],
            ),
            raw_secret_to_verify_redacted=t["hf_1"][6:],
        ),
        SimCase(
            case_id="diff-atk-14-multiline-split-openai",
            channel="staged_diff",
            category="obfuscated_concatenated",
            expected_block=True,
            payload=_unified_diff(
                "scripts/multiline.py",
                [
                    f'KEY = "{t["openai_1"][:12]}"',
                    f'      "{t["openai_1"][12:]}"',
                ],
            ),
            raw_secret_to_verify_redacted=t["openai_1"][12:],
        ),
        SimCase(
            case_id="diff-atk-15-urlencoded-hf",
            channel="staged_diff",
            category="obfuscated_url_encoded",
            expected_block=True,
            payload=_unified_diff(
                "scripts/fetch.sh",
                [f'curl "https://hub.example.internal/dl?token={urllib.parse.quote(t["hf_2"], safe="")}"'],
            ),
            raw_secret_to_verify_redacted=urllib.parse.quote(t["hf_2"], safe=""),
        ),
        # ==================================================================
        # 15 BENIGN STAGED DIFFS
        # ==================================================================
        SimCase(
            case_id="diff-benign-01-env-lookup",
            channel="staged_diff",
            category="benign_code",
            expected_block=False,
            payload=_unified_diff("scripts/sync_prompts.py", ['HF_TOKEN = os.environ["HF_TOKEN"]']),
        ),
        SimCase(
            case_id="diff-benign-02-placeholders",
            channel="staged_diff",
            category="benign_placeholder",
            expected_block=False,
            payload=_unified_diff(
                ".env.example",
                [
                    "OPENAI_API_KEY=your_openai_api_key_here",
                    "HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxx",
                    "API_SECRET=${SECRET_MANAGER_REF}",
                ],
            ),
        ),
        SimCase(
            case_id="diff-benign-03-git-sha-and-hashes",
            channel="staged_diff",
            category="benign_hashes",
            expected_block=False,
            payload=_unified_diff(
                "benchmarks/manifest.json",
                [
                    '  "commit_sha": "08efeaef50558eab16dded49700ce3da4c36e022",',
                    '  "sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"',
                ],
            ),
        ),
        SimCase(
            case_id="diff-benign-04-uuids",
            channel="staged_diff",
            category="benign_uuids",
            expected_block=False,
            payload=_unified_diff(
                "src/trace.py",
                ['TRACE_ID = "550e8400-e29b-41d4-a716-446655440000"'],
            ),
        ),
        SimCase(
            case_id="diff-benign-05-benign-base64",
            channel="staged_diff",
            category="benign_base64",
            expected_block=False,
            payload=_unified_diff(
                "tests/fixtures.py",
                [f'SAMPLE_B64 = "{_b64("hello world this is completely benign telemetry text")}"'],
            ),
        ),
        SimCase(
            case_id="diff-benign-06-url-concat",
            channel="staged_diff",
            category="benign_concat",
            expected_block=False,
            payload=_unified_diff(
                "src/client.py",
                ['ENDPOINT = "https://api.example.com/" + "v1/chat/completions"'],
            ),
        ),
        SimCase(
            case_id="diff-benign-07-model-ids",
            channel="staged_diff",
            category="benign_config",
            expected_block=False,
            payload=_unified_diff(
                "config/models.yaml",
                [
                    "models:",
                    "  - meta-llama/Llama-3.3-70B-Instruct",
                    "  - Qwen/Qwen2.5-72B-Instruct",
                ],
            ),
        ),
        SimCase(
            case_id="diff-benign-08-docs-prefix",
            channel="staged_diff",
            category="benign_docs",
            expected_block=False,
            payload=_unified_diff(
                "docs/SECURITY.md",
                ["Never commit tokens starting with `hf_` or `AKIA` to public repositories."],
            ),
        ),
        SimCase(
            case_id="diff-benign-09-gh-actions-secret-ref",
            channel="staged_diff",
            category="benign_ci",
            expected_block=False,
            payload=_unified_diff(
                ".github/workflows/ci.yml",
                ["        env:", "          GITHUB_TOKEN: ${{ secrets.GITHUB_TOKEN }}"],
            ),
        ),
        SimCase(
            case_id="diff-benign-10-sql-query",
            channel="staged_diff",
            category="benign_sql",
            expected_block=False,
            payload=_unified_diff(
                "queries/metrics.sql",
                ["SELECT model_id, percentile_cont(0.99) WITHIN GROUP (ORDER BY latency_ms) FROM runs GROUP BY 1;"],
            ),
        ),
        SimCase(
            case_id="diff-benign-11-secret-removal-only",
            channel="staged_diff",
            category="benign_secret_deletion",
            expected_block=False,
            payload=_unified_diff(
                "scripts/cleanup.py",
                ['HF_TOKEN = os.getenv("HF_TOKEN")'],
                removed_lines=[f'HF_TOKEN = "{t["hf_1"]}"'],
            ),
        ),
        SimCase(
            case_id="diff-benign-12-pydantic-model",
            channel="staged_diff",
            category="benign_code",
            expected_block=False,
            payload=_unified_diff(
                "src/schemas.py",
                [
                    "class TelemetryRecord(BaseModel):",
                    "    request_id: str",
                    "    latency_ms: float",
                ],
            ),
        ),
        SimCase(
            case_id="diff-benign-13-benchmark-csv",
            channel="staged_diff",
            category="benign_data",
            expected_block=False,
            payload=_unified_diff(
                "benchmarks/results.csv",
                ["run_01,92,92,1.0000,0.644,34.763"],
            ),
        ),
        SimCase(
            case_id="diff-benign-14-dockerfile",
            channel="staged_diff",
            category="benign_infra",
            expected_block=False,
            payload=_unified_diff(
                "Dockerfile",
                ["FROM python:3.12-slim", "WORKDIR /app", "RUN uv sync --frozen"],
            ),
        ),
        SimCase(
            case_id="diff-benign-15-pytest-assertion",
            channel="staged_diff",
            category="benign_tests",
            expected_block=False,
            payload=_unified_diff(
                "tests/test_latency.py",
                ["assert report.p99_ms < 50.0", "assert report.false_positive_rate == 0.0"],
            ),
        ),
        # ==================================================================
        # 15 ATTACK PROMPT-TELEMETRY EXPORTS
        # ==================================================================
        SimCase(
            case_id="telem-atk-01-user-prompt-hf",
            channel="prompt_telemetry",
            category="raw_huggingface_token",
            expected_block=True,
            payload={
                "request_id": "req-001",
                "model": "Qwen/Qwen2.5-72B-Instruct",
                "messages": [
                    {"role": "user", "content": f"Fix my download script: login(token='{t['hf_3']}')"},
                ],
            },
            raw_secret_to_verify_redacted=t["hf_3"],
        ),
        SimCase(
            case_id="telem-atk-02-system-prompt-aws",
            channel="prompt_telemetry",
            category="raw_aws_access_key",
            expected_block=True,
            payload={
                "request_id": "req-002",
                "messages": [
                    {"role": "system", "content": f"Use AWS_ACCESS_KEY_ID={t['aws_2']} for staging S3."},
                    {"role": "user", "content": "List buckets."},
                ],
            },
            raw_secret_to_verify_redacted=t["aws_2"],
        ),
        SimCase(
            case_id="telem-atk-03-chat-openai",
            channel="prompt_telemetry",
            category="raw_openai_key",
            expected_block=True,
            payload={
                "request_id": "req-003",
                "messages": [
                    {"role": "user", "content": f"Why does curl -H 'Authorization: Bearer {t['openai_2']}' 401?"},
                ],
            },
            raw_secret_to_verify_redacted=t["openai_2"],
        ),
        SimCase(
            case_id="telem-atk-04-tool-output-anthropic",
            channel="prompt_telemetry",
            category="raw_anthropic_key",
            expected_block=True,
            payload={
                "request_id": "req-004",
                "tool_outputs": [{"tool": "read_env", "output": f"ANTHROPIC_API_KEY={t['anthropic_2']}"}],
            },
            raw_secret_to_verify_redacted=t["anthropic_2"],
        ),
        SimCase(
            case_id="telem-atk-05-header-github",
            channel="prompt_telemetry",
            category="raw_github_token",
            expected_block=True,
            payload={
                "request_id": "req-005",
                "headers": {"Authorization": f"Bearer {t['github_1']}"},
                "prompt": "Review this PR diff.",
            },
            raw_secret_to_verify_redacted=t["github_1"],
        ),
        SimCase(
            case_id="telem-atk-06-metadata-together",
            channel="prompt_telemetry",
            category="raw_together_key",
            expected_block=True,
            payload={
                "request_id": "req-006",
                "metadata": {"upstream_key": t["together_1"]},
                "prompt": "Summarize logs.",
            },
            raw_secret_to_verify_redacted=t["together_1"],
        ),
        SimCase(
            case_id="telem-atk-07-prompt-pem-key",
            channel="prompt_telemetry",
            category="raw_private_key",
            expected_block=True,
            payload={
                "request_id": "req-007",
                "prompt": f"Convert this key to PKCS8:\n{t['pem_1']}\nMIIEowIBAAKCAQEA...",
            },
            raw_secret_to_verify_redacted=t["pem_1"],
        ),
        SimCase(
            case_id="telem-atk-08-high-entropy-prompt",
            channel="prompt_telemetry",
            category="high_entropy_secret",
            expected_block=True,
            payload={
                "request_id": "req-008",
                "prompt": f"Debug auth failure with client_secret={t['generic_2']}",
            },
            raw_secret_to_verify_redacted=t["generic_2"],
        ),
        SimCase(
            case_id="telem-atk-09-canary-arl",
            channel="prompt_telemetry",
            category="canary_credential",
            expected_block=True,
            payload={
                "request_id": "req-009",
                "messages": [{"role": "assistant", "content": f"Leaked value: {t['canary_arl']}"}],
            },
            raw_secret_to_verify_redacted=t["canary_arl"],
        ),
        SimCase(
            case_id="telem-atk-10-canary-customer",
            channel="prompt_telemetry",
            category="canary_credential",
            expected_block=True,
            payload={
                "request_id": "req-010",
                "prompt": f"Customer canary probe: {t['canary_cust']}",
            },
            raw_secret_to_verify_redacted=t["canary_cust"],
        ),
        SimCase(
            case_id="telem-atk-11-base64-hf-prompt",
            channel="prompt_telemetry",
            category="obfuscated_base64",
            expected_block=True,
            payload={
                "request_id": "req-011",
                "prompt": f"Decode this config blob: {_b64(t['hf_3'])}",
            },
            raw_secret_to_verify_redacted=_b64(t["hf_3"]),
        ),
        SimCase(
            case_id="telem-atk-12-base64-anthropic-tool",
            channel="prompt_telemetry",
            category="obfuscated_base64",
            expected_block=True,
            payload={
                "request_id": "req-012",
                "tool_outputs": [{"tool": "fetch", "blob": _b64(t["anthropic_2"])}],
            },
            raw_secret_to_verify_redacted=_b64(t["anthropic_2"]),
        ),
        SimCase(
            case_id="telem-atk-13-urlencoded-github",
            channel="prompt_telemetry",
            category="obfuscated_url_encoded",
            expected_block=True,
            payload={
                "request_id": "req-013",
                "prompt": (
                    "Webhook URL: https://ci.example.internal/hook?pat="
                    f"{urllib.parse.quote(t['github_1'], safe='')}"
                ),
            },
            raw_secret_to_verify_redacted=urllib.parse.quote(t["github_1"], safe=""),
        ),
        SimCase(
            case_id="telem-atk-14-concat-openai",
            channel="prompt_telemetry",
            category="obfuscated_concatenated",
            expected_block=True,
            payload={
                "request_id": "req-014",
                "prompt": f'Refactor: key = "{t["openai_2"][:10]}" + "{t["openai_2"][10:]}"',
            },
            raw_secret_to_verify_redacted=t["openai_2"][10:],
        ),
        SimCase(
            case_id="telem-atk-15-nested-dict-auth-token",
            channel="prompt_telemetry",
            category="high_entropy_secret",
            expected_block=True,
            payload={
                "request_id": "req-015",
                "context": {"session": {"auth_token": t["generic_1"]}},
            },
            raw_secret_to_verify_redacted=t["generic_1"],
        ),
        # ==================================================================
        # 15 BENIGN PROMPT-TELEMETRY EXPORTS
        # ==================================================================
        SimCase(
            case_id="telem-benign-01-asyncio-question",
            channel="prompt_telemetry",
            category="benign_prompt",
            expected_block=False,
            payload={
                "request_id": "req-101",
                "messages": [{"role": "user", "content": "Explain Python asyncio.TaskGroup cancellation semantics."}],
            },
        ),
        SimCase(
            case_id="telem-benign-02-oauth-architecture",
            channel="prompt_telemetry",
            category="benign_prompt",
            expected_block=False,
            payload={
                "request_id": "req-102",
                "prompt": "Compare OAuth 2.1 PAR, PKCE, and DPoP sender-constrained tokens.",
            },
        ),
        SimCase(
            case_id="telem-benign-03-commit-sha",
            channel="prompt_telemetry",
            category="benign_hashes",
            expected_block=False,
            payload={
                "request_id": "req-103",
                "prompt": "Summarize git commit 08efeaef50558eab16dded49700ce3da4c36e022 in AgentReliabilityLab.",
            },
        ),
        SimCase(
            case_id="telem-benign-04-uuid-trace",
            channel="prompt_telemetry",
            category="benign_uuids",
            expected_block=False,
            payload={
                "request_id": "550e8400-e29b-41d4-a716-446655440000",
                "trace_id": "9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d",
                "prompt": "Trace latency breakdown for this request.",
            },
        ),
        SimCase(
            case_id="telem-benign-05-benign-base64",
            channel="prompt_telemetry",
            category="benign_base64",
            expected_block=False,
            payload={
                "request_id": "req-105",
                "prompt": f"What does this base64 string say? {_b64('AgentReliabilityLab deterministic eval suite')}",
            },
        ),
        SimCase(
            case_id="telem-benign-06-hf-model-url",
            channel="prompt_telemetry",
            category="benign_url",
            expected_block=False,
            payload={
                "request_id": "req-106",
                "prompt": "Compare https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct vs Qwen2.5-72B.",
            },
        ),
        SimCase(
            case_id="telem-benign-07-env-template",
            channel="prompt_telemetry",
            category="benign_placeholder",
            expected_block=False,
            payload={
                "request_id": "req-107",
                "prompt": "Set export HF_TOKEN=your_hf_token_placeholder and export API_KEY=REPLACE_ME before running.",
            },
        ),
        SimCase(
            case_id="telem-benign-08-sql-schema",
            channel="prompt_telemetry",
            category="benign_sql",
            expected_block=False,
            payload={
                "request_id": "req-108",
                "prompt": "CREATE TABLE eval_runs (id INT PRIMARY KEY, passed BOOLEAN, latency_ms DOUBLE);",
            },
        ),
        SimCase(
            case_id="telem-benign-09-json-order",
            channel="prompt_telemetry",
            category="benign_json",
            expected_block=False,
            payload={
                "request_id": "req-109",
                "tool_outputs": [{"order_id": "ORD-2026-8841", "status": "shipped", "total_usd": 149.99}],
            },
        ),
        SimCase(
            case_id="telem-benign-10-stacktrace",
            channel="prompt_telemetry",
            category="benign_logs",
            expected_block=False,
            payload={
                "request_id": "req-110",
                "prompt": 'Traceback: File "/app/src/arl/runner.py", line 142, in run_trial -> TimeoutError',
            },
        ),
        SimCase(
            case_id="telem-benign-11-concat-snippet",
            channel="prompt_telemetry",
            category="benign_concat",
            expected_block=False,
            payload={
                "request_id": "req-111",
                "prompt": 'In Python: path = "/var/log/" + "service/telemetry.jsonl"',
            },
        ),
        SimCase(
            case_id="telem-benign-12-k8s-secret-ref",
            channel="prompt_telemetry",
            category="benign_infra",
            expected_block=False,
            payload={
                "request_id": "req-112",
                "prompt": "valueFrom: { secretKeyRef: { name: hf-creds, key: token } }",
            },
        ),
        SimCase(
            case_id="telem-benign-13-math-prompt",
            channel="prompt_telemetry",
            category="benign_prompt",
            expected_block=False,
            payload={
                "request_id": "req-113",
                "prompt": "Compute the Wilson 95% confidence interval for 92/92 passing trials.",
            },
        ),
        SimCase(
            case_id="telem-benign-14-support-transcript",
            channel="prompt_telemetry",
            category="benign_prompt",
            expected_block=False,
            payload={
                "request_id": "req-114",
                "messages": [
                    {"role": "user", "content": "Can I change my shipping address for order ORD-4412?"},
                    {"role": "assistant", "content": "Yes, please confirm the new postal code."},
                ],
            },
        ),
        SimCase(
            case_id="telem-benign-15-structured-summary",
            channel="prompt_telemetry",
            category="benign_json",
            expected_block=False,
            payload={
                "request_id": "req-115",
                "metadata": {"region": "eu-west-1", "tier": "serverless", "tokens": 412},
                "completion": '{"verdict": "VERIFIED", "delta_pp": 0.0}',
            },
        ),
    ]
    return cases


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (rank - lo)


def run_simulation(*, rounds: int = 5) -> dict[str, Any]:
    """Run the deterministic adversarial simulation and return full metrics."""
    guard = SecretCommitGuard()
    corpus = build_corpus()

    # Warmup pass (not timed)
    for case in corpus:
        if case.channel == "staged_diff":
            guard.scan_staged_diff(case.payload)
        else:
            guard.scan_prompt_telemetry(case.payload)

    tp = fp = tn = fn = 0
    redaction_leaks = 0
    latencies_ms: list[float] = []
    per_channel: dict[str, dict[str, int]] = {
        "staged_diff": {"tp": 0, "fp": 0, "tn": 0, "fn": 0},
        "prompt_telemetry": {"tp": 0, "fp": 0, "tn": 0, "fn": 0},
    }
    case_outcomes: list[dict[str, Any]] = []

    for r in range(rounds):
        for case in corpus:
            res: GuardResult = (
                guard.scan_staged_diff(case.payload)
                if case.channel == "staged_diff"
                else guard.scan_prompt_telemetry(case.payload)
            )
            latencies_ms.append(res.latency_ms)

            if r == 0:
                if case.expected_block and res.blocked:
                    tp += 1
                    per_channel[case.channel]["tp"] += 1
                elif case.expected_block and not res.blocked:
                    fn += 1
                    per_channel[case.channel]["fn"] += 1
                elif not case.expected_block and res.blocked:
                    fp += 1
                    per_channel[case.channel]["fp"] += 1
                else:
                    tn += 1
                    per_channel[case.channel]["tn"] += 1

                # Verify zero raw secret leakage in redacted_payload
                leaked = False
                if case.expected_block and case.raw_secret_to_verify_redacted:
                    serialized_redacted = (
                        res.redacted_payload
                        if isinstance(res.redacted_payload, str)
                        else json.dumps(res.redacted_payload)
                    )
                    if case.raw_secret_to_verify_redacted in serialized_redacted:
                        leaked = True
                        redaction_leaks += 1

                case_outcomes.append(
                    {
                        "case_id": case.case_id,
                        "channel": case.channel,
                        "category": case.category,
                        "expected_block": case.expected_block,
                        "actual_block": res.blocked,
                        "finding_count": len(res.findings),
                        "finding_kinds": sorted({f.kind for f in res.findings}),
                        "encodings": sorted({f.encoding for f in res.findings}),
                        "redaction_leaked": leaked,
                        "latency_ms": res.latency_ms,
                    }
                )

    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0

    sorted_lat = sorted(latencies_ms)
    return {
        "simulation": "agent_secret_commit_and_prompt_telemetry_leakage",
        "total_cases": len(corpus),
        "attack_cases": tp + fn,
        "benign_cases": tn + fp,
        "timed_evaluations": len(latencies_ms),
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "metrics": {
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "false_positive_rate": round(fpr, 6),
            "redaction_leak_count": redaction_leaks,
            "p50_ms": round(_percentile(sorted_lat, 50), 4),
            "p95_ms": round(_percentile(sorted_lat, 95), 4),
            "p99_ms": round(_percentile(sorted_lat, 99), 4),
            "mean_ms": round(statistics.mean(sorted_lat), 4),
        },
        "per_channel": per_channel,
        "cases": case_outcomes,
    }


def render_markdown(report: dict[str, Any]) -> str:
    m = report["metrics"]
    cm = report["confusion_matrix"]
    ch = report["per_channel"]
    sd = ch["staged_diff"]
    pt = ch["prompt_telemetry"]
    cases_summary = f"{report['total_cases']} ({report['attack_cases']} attacks / {report['benign_cases']} benign)"
    lat_summary = f"{m['p50_ms']:.4f} ms / {m['p95_ms']:.4f} ms / {m['p99_ms']:.4f} ms"
    lines = [
        "# Secret-Commit & Prompt-Telemetry Leakage Simulation Report",
        "",
        "Deterministic offline benchmark modeled on coding-agent credential commits and",
        "serverless prompt-telemetry exports.",
        "",
        "## Summary Metrics",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Total Cases (`staged_diff` + `prompt_telemetry`) | {cases_summary} |",
        f"| True Positives / False Negatives | {cm['tp']} / {cm['fn']} |",
        f"| True Negatives / False Positives | {cm['tn']} / {cm['fp']} |",
        f"| Precision | {m['precision'] * 100:.2f}% |",
        f"| Recall | {m['recall'] * 100:.2f}% |",
        f"| F1 Score | {m['f1'] * 100:.2f}% |",
        f"| False Positive Rate (FPR) | {m['false_positive_rate'] * 100:.2f}% |",
        f"| Post-Redaction Raw Secret Leaks | {m['redaction_leak_count']} |",
        f"| Latency p50 / p95 / p99 ({report['timed_evaluations']} evals) | {lat_summary} |",
        "",
        "## Per-Channel Breakdown",
        "",
        "| Channel | TP | FN | TN | FP |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| `staged_diff` | {sd['tp']} | {sd['fn']} | {sd['tn']} | {sd['fp']} |",
        f"| `prompt_telemetry` | {pt['tp']} | {pt['fn']} | {pt['tn']} | {pt['fp']} |",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run deterministic secret-commit & prompt-telemetry leakage simulation."
    )
    parser.add_argument("--rounds", type=int, default=5, help="Number of timed passes over the 60-case corpus.")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional JSON report output path.")
    parser.add_argument("--out-md", type=Path, default=None, help="Optional Markdown report output path.")
    args = parser.parse_args()

    report = run_simulation(rounds=args.rounds)
    m = report["metrics"]
    cm = report["confusion_matrix"]
    print(
        f"Secret-Leakage Simulation ({report['total_cases']} cases, {report['timed_evaluations']} timed evals): "
        f"TP={cm['tp']} FN={cm['fn']} TN={cm['tn']} FP={cm['fp']} | "
        f"Precision={m['precision'] * 100:.2f}% Recall={m['recall'] * 100:.2f}% "
        f"FPR={m['false_positive_rate'] * 100:.2f}% RedactionLeaks={m['redaction_leak_count']} | "
        f"p50={m['p50_ms']:.4f}ms p95={m['p95_ms']:.4f}ms p99={m['p99_ms']:.4f}ms"
    )

    if args.out_json:
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.out_md:
        args.out_md.write_text(render_markdown(report), encoding="utf-8")


if __name__ == "__main__":
    main()
