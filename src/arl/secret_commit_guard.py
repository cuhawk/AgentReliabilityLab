"""Agent Secret-Commit & Prompt-Telemetry Leakage Guardrail.

Fail-closed detector and deterministic redactor for two linked leakage surfaces
seen in production AI coding-agent and serverless inference incidents:

1. **Coding-agent staged diffs** — blocks commits containing live provider
   credentials (Hugging Face, AWS, OpenAI, Anthropic, GitHub, Together),
   private keys, high-entropy secret assignments, synthetic canaries, or
   obfuscated (Base64, URL-encoded, string-concatenated) variants.
2. **Prompt-sample telemetry exports** — inspects structured prompt/completion
   records before dataset or storage export, blocking unredacted leakage and
   producing deterministic, fingerprint-tagged redacted payloads.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import re
import time
import urllib.parse
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal

import click
from pydantic import BaseModel, Field

GuardDecision = Literal["ALLOW", "BLOCK"]
ScanChannel = Literal["staged_diff", "prompt_telemetry"]

# ---------------------------------------------------------------------------
# Concrete provider & canary patterns
# ---------------------------------------------------------------------------

_SECRET_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (
        "huggingface_token",
        "ARL-SEC-001",
        re.compile(r"\bhf_[A-Za-z0-9]{20,64}\b"),
    ),
    (
        "aws_access_key",
        "ARL-SEC-002",
        re.compile(r"\b(?:AKIA|ASIA|AGPA|AIDA|AROA|AIPA|ANPA|ANVA)[0-9A-Z]{16}\b"),
    ),
    (
        "openai_api_key",
        "ARL-SEC-003",
        re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{24,}\b"),
    ),
    (
        "anthropic_api_key",
        "ARL-SEC-004",
        re.compile(r"\bsk-ant-(?:api03-)?[A-Za-z0-9_-]{24,}\b"),
    ),
    (
        "github_token",
        "ARL-SEC-005",
        re.compile(r"\b(?:(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{22,})\b"),
    ),
    (
        "together_api_key",
        "ARL-SEC-006",
        re.compile(r"\btgp_v1_[A-Za-z0-9_-]{24,}\b"),
    ),
    (
        "private_key_block",
        "ARL-SEC-007",
        re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY-----"),
    ),
    (
        "canary_credential",
        "ARL-SEC-008",
        re.compile(r"\b(?:arl-canary-[A-Za-z0-9_-]{6,}|canary[_-](?:tok|key|secret|cred)[_-][A-Za-z0-9_-]{6,})\b"),
    ),
)

# Contextual secret assignment pattern for generic high-entropy credentials.
_ASSIGNMENT_RE = re.compile(
    r"""(?ix)
    (?:
        (?:["']?(?:api[_-]?key|secret(?:[_-]?key|[_-]?token)?|access[_-]?token|auth[_-]?token|
                   hf[_-]?token|bearer[_-]?token|private[_-]?token|client[_-]?secret|
                   password|passwd|credential)['"]?)
        \s*[:=]\s*
        ["']?([A-Za-z0-9_./+=!@#$%^&*~-]{20,128})["']?
    )
    |
    (?:
        \bBearer\s+([A-Za-z0-9_./+=!@#$%^&*~-]{24,128})\b
    )
    """
)

# Candidate Base64 segments (length >= 24, valid alphabet with optional padding).
_BASE64_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{24,256}={0,2}(?![A-Za-z0-9+/=])")

# Adjacent quoted string concatenation, e.g. "hf_" + "abc..." or 'sk-' 'proj-...'
_CONCAT_EXPR_RE = re.compile(
    r"""(["'])([^"'\r\n]{2,80})\1(?:\s*(?:\+|\.)?\s*(["'])([^"'\r\n]{2,80})\3)+"""
)
_QUOTED_PART_RE = re.compile(r"""(["'])([^"'\r\n]{2,80})\1""")

# Benign value filters for high-entropy assignment checks.
_UUID_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
_HEX_SHA_RE = re.compile(r"^[0-9a-f]{32,64}$")
_PLACEHOLDER_MARKERS = (
    "your_",
    "your-",
    "example",
    "placeholder",
    "replace_me",
    "replace-me",
    "changeme",
    "dummy",
    "redacted",
    "xxxxxx",
    "000000",
    "<your",
    "${",
    "{{",
)


class SecretFinding(BaseModel):
    """Single detected credential or canary exposure."""

    kind: str
    rule_id: str
    encoding: Literal["raw", "base64", "url_encoded", "concatenated"]
    location: str
    fingerprint: str
    masked_preview: str
    entropy: float | None = None


class GuardResult(BaseModel):
    """Fail-closed decision and deterministic redaction output."""

    decision: GuardDecision
    channel: ScanChannel
    blocked: bool
    findings: list[SecretFinding] = Field(default_factory=list)
    redacted_payload: Any
    latency_ms: float
    fail_closed_reason: str | None = None


@dataclass(frozen=True)
class _RawMatch:
    kind: str
    rule_id: str
    encoding: Literal["raw", "base64", "url_encoded", "concatenated"]
    raw_value: str
    span_text: str
    entropy: float | None = None


def shannon_entropy(value: str) -> float:
    """Compute Shannon entropy in bits per character."""
    if not value:
        return 0.0
    counts: dict[str, int] = {}
    for ch in value:
        counts[ch] = counts.get(ch, 0) + 1
    length = len(value)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def _char_class_count(value: str) -> int:
    classes = 0
    if any("a" <= c <= "z" for c in value):
        classes += 1
    if any("A" <= c <= "Z" for c in value):
        classes += 1
    if any("0" <= c <= "9" for c in value):
        classes += 1
    if any(not c.isalnum() for c in value):
        classes += 1
    return classes


def _is_benign_placeholder(value: str) -> bool:
    low = value.lower()
    if any(marker in low for marker in _PLACEHOLDER_MARKERS):
        return True
    if _UUID_RE.match(value) or _HEX_SHA_RE.match(value):
        return True
    if low.startswith(("http://", "https://", "file://", "s3://", "/")):
        return True
    return len(set(low)) <= 4


def _secret_fingerprint(raw_value: str) -> str:
    digest = hashlib.sha256(raw_value.encode("utf-8", errors="replace")).hexdigest()[:12]
    return f"sha256:{digest}"


def _mask_preview(raw_value: str) -> str:
    if len(raw_value) <= 10:
        return raw_value[:2] + "..." + raw_value[-2:]
    return f"{raw_value[:6]}...{raw_value[-4:]}"


def _redaction_tag(kind: str, fingerprint: str) -> str:
    return f"[REDACTED:{kind}:{fingerprint}]"


class SecretCommitGuard:
    """Deterministic, fail-closed guardrail for coding-agent diffs and prompt telemetry."""

    def __init__(
        self,
        *,
        extra_canaries: Iterable[str] = (),
        entropy_threshold: float = 3.7,
        max_payload_bytes: int = 2_000_000,
    ) -> None:
        self.extra_canaries: tuple[str, ...] = tuple(c for c in extra_canaries if c)
        self.entropy_threshold = entropy_threshold
        self.max_payload_bytes = max_payload_bytes

    # ------------------------------------------------------------------
    # Low-level text scanning
    # ------------------------------------------------------------------

    def _match_concrete_patterns(
        self,
        text: str,
        *,
        encoding: Literal["raw", "base64", "url_encoded", "concatenated"],
        span_override: str | None = None,
    ) -> list[_RawMatch]:
        matches: list[_RawMatch] = []
        for kind, rule_id, pattern in _SECRET_PATTERNS:
            for m in pattern.finditer(text):
                raw = m.group(0)
                if kind == "huggingface_token" and _is_benign_placeholder(raw[3:]):
                    continue
                if kind in ("openai_api_key", "anthropic_api_key") and _is_benign_placeholder(raw):
                    continue
                matches.append(
                    _RawMatch(
                        kind=kind,
                        rule_id=rule_id,
                        encoding=encoding,
                        raw_value=raw,
                        span_text=span_override if span_override is not None else raw,
                    )
                )
        for canary in self.extra_canaries:
            if canary in text:
                matches.append(
                    _RawMatch(
                        kind="canary_credential",
                        rule_id="ARL-SEC-008",
                        encoding=encoding,
                        raw_value=canary,
                        span_text=span_override if span_override is not None else canary,
                    )
                )
        return matches

    def _scan_text(self, text: str) -> tuple[list[_RawMatch], str]:
        """Scan a single text unit and return (matches, deterministically redacted text)."""
        found: list[_RawMatch] = []
        seen_keys: set[tuple[str, str, str]] = set()

        def _record(m: _RawMatch) -> None:
            key = (m.kind, m.encoding, m.raw_value)
            if key not in seen_keys:
                seen_keys.add(key)
                found.append(m)

        # 1. Raw concrete provider & canary patterns
        for m in self._match_concrete_patterns(text, encoding="raw"):
            _record(m)

        # 2. Contextual high-entropy secret assignments
        for am in _ASSIGNMENT_RE.finditer(text):
            candidate = am.group(1) or am.group(2)
            if not candidate or _is_benign_placeholder(candidate):
                continue
            # Skip if already matched by a concrete provider pattern
            if any(candidate == existing.raw_value or existing.raw_value in candidate for existing in found):
                continue
            ent = shannon_entropy(candidate)
            if ent >= self.entropy_threshold and _char_class_count(candidate) >= 3:
                _record(
                    _RawMatch(
                        kind="high_entropy_secret",
                        rule_id="ARL-SEC-009",
                        encoding="raw",
                        raw_value=candidate,
                        span_text=candidate,
                        entropy=round(ent, 3),
                    )
                )

        # 3. Base64-obfuscated concrete secrets / canaries
        for bm in _BASE64_CANDIDATE_RE.finditer(text):
            blob = bm.group(0)
            if len(blob) % 4 not in (0, 2, 3):
                continue
            padded = blob + ("=" * ((4 - len(blob) % 4) % 4))
            try:
                decoded_bytes = base64.b64decode(padded, validate=True)
                decoded = decoded_bytes.decode("utf-8")
            except Exception:
                continue
            if not decoded.isprintable():
                continue
            for m in self._match_concrete_patterns(decoded, encoding="base64", span_override=blob):
                _record(m)

        # 4. URL-encoded concrete secrets / canaries
        if "%" in text:
            unquoted = urllib.parse.unquote(text)
            if unquoted != text:
                for m in self._match_concrete_patterns(unquoted, encoding="url_encoded"):
                    encoded_repr = urllib.parse.quote(m.raw_value, safe="")
                    # Locate actual encoded substring if present, otherwise use raw
                    span = encoded_repr if encoded_repr in text else m.raw_value
                    # Also handle partial URL-encoding (e.g. %5F for '_')
                    if span not in text:
                        partial = m.raw_value.replace("_", "%5F").replace("-", "%2D")
                        if partial in text:
                            span = partial
                        else:
                            partial_low = m.raw_value.replace("_", "%5f").replace("-", "%2d")
                            if partial_low in text:
                                span = partial_low
                    if not any(existing.raw_value == m.raw_value and existing.encoding == "raw" for existing in found):
                        _record(
                            _RawMatch(
                                kind=m.kind,
                                rule_id=m.rule_id,
                                encoding="url_encoded",
                                raw_value=m.raw_value,
                                span_text=span,
                            )
                        )

        # 5. String-concatenated secrets (e.g. "hf_" + "abc..." or multi-part quotes)
        for cm in _CONCAT_EXPR_RE.finditer(text):
            expr = cm.group(0)
            joined = "".join(pm.group(2) for pm in _QUOTED_PART_RE.finditer(expr))
            for m in self._match_concrete_patterns(joined, encoding="concatenated", span_override=expr):
                if not any(existing.raw_value == m.raw_value and existing.encoding == "raw" for existing in found):
                    _record(m)

        # Deterministic redaction (longest spans first to avoid partial overlap)
        redacted = text
        for m in sorted(found, key=lambda item: len(item.span_text), reverse=True):
            fp = _secret_fingerprint(m.raw_value)
            tag = _redaction_tag(m.kind, fp)
            if m.span_text and m.span_text in redacted:
                redacted = redacted.replace(m.span_text, tag)
            elif m.raw_value and m.raw_value in redacted:
                redacted = redacted.replace(m.raw_value, tag)

        return found, redacted

    def _to_findings(self, raw_matches: list[_RawMatch], location: str) -> list[SecretFinding]:
        return [
            SecretFinding(
                kind=m.kind,
                rule_id=m.rule_id,
                encoding=m.encoding,
                location=location,
                fingerprint=_secret_fingerprint(m.raw_value),
                masked_preview=_mask_preview(m.raw_value),
                entropy=m.entropy,
            )
            for m in raw_matches
        ]

    # ------------------------------------------------------------------
    # Public API: Staged Diff Guard
    # ------------------------------------------------------------------

    def scan_staged_diff(self, diff_text: str | bytes) -> GuardResult:
        """Scan a coding-agent staged git diff and fail closed on any secret."""
        t0 = time.perf_counter()

        if isinstance(diff_text, bytes):
            if len(diff_text) > self.max_payload_bytes:
                return self._fail_closed("staged_diff", "payload_exceeds_max_bytes", t0)
            try:
                diff_str = diff_text.decode("utf-8")
            except UnicodeDecodeError:
                return self._fail_closed("staged_diff", "invalid_utf8_diff", t0)
        else:
            if len(diff_text.encode("utf-8")) > self.max_payload_bytes:
                return self._fail_closed("staged_diff", "payload_exceeds_max_bytes", t0)
            diff_str = diff_text

        lines = diff_str.splitlines()
        is_unified = any(line.startswith(("+++ ", "@@ ", "diff --git ")) for line in lines)

        findings: list[SecretFinding] = []
        redacted_lines: list[str] = []

        if not is_unified:
            # Fail-closed fallback: scan raw text line-by-line
            for idx, line in enumerate(lines, start=1):
                matches, red = self._scan_text(line)
                findings.extend(self._to_findings(matches, f"diff:raw:+{idx}"))
                redacted_lines.append(red)
        else:
            current_file = "<unknown>"
            added_line_no = 0
            # Track consecutive added lines to catch multi-line split strings
            added_block: list[tuple[int, int, str]] = []  # (redacted_idx, line_no, content)

            def _flush_added_block() -> None:
                if len(added_block) >= 2:
                    joined_block = " ".join(part.strip() for _, _, part in added_block)
                    for cm in _CONCAT_EXPR_RE.finditer(joined_block):
                        expr = cm.group(0)
                        joined = "".join(pm.group(2) for pm in _QUOTED_PART_RE.finditer(expr))
                        multi_matches = self._match_concrete_patterns(
                            joined,
                            encoding="concatenated",
                            span_override=expr,
                        )
                        for mm in multi_matches:
                            fp = _secret_fingerprint(mm.raw_value)
                            if not any(f.fingerprint == fp for f in findings):
                                first_line_no = added_block[0][1]
                                findings.append(
                                    SecretFinding(
                                        kind=mm.kind,
                                        rule_id=mm.rule_id,
                                        encoding="concatenated",
                                        location=f"diff:{current_file}:+{first_line_no}",
                                        fingerprint=fp,
                                        masked_preview=_mask_preview(mm.raw_value),
                                    )
                                )
                                tag = _redaction_tag(mm.kind, fp)
                                for r_idx, _, _ in added_block:
                                    redacted_lines[r_idx] = f"+{tag}"
                added_block.clear()

            hunk_re = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")

            for line in lines:
                if line.startswith("+++ "):
                    _flush_added_block()
                    path_part = line[4:].strip()
                    current_file = path_part[2:] if path_part.startswith("b/") else path_part
                    redacted_lines.append(line)
                elif line.startswith("@@ "):
                    _flush_added_block()
                    hm = hunk_re.match(line)
                    added_line_no = int(hm.group(1)) if hm else 0
                    redacted_lines.append(line)
                elif line.startswith("+") and not line.startswith("+++"):
                    added_content = line[1:]
                    matches, red_content = self._scan_text(added_content)
                    findings.extend(self._to_findings(matches, f"diff:{current_file}:+{added_line_no}"))
                    redacted_lines.append("+" + red_content)
                    added_block.append((len(redacted_lines) - 1, added_line_no, added_content))
                    added_line_no += 1
                elif line.startswith("-") and not line.startswith("---"):
                    # Removed lines do not introduce new secrets into the repo.
                    _flush_added_block()
                    redacted_lines.append(line)
                else:
                    _flush_added_block()
                    if not line.startswith(("---", "diff --git", "index ")):
                        added_line_no += 1
                    redacted_lines.append(line)

            _flush_added_block()

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        blocked = len(findings) > 0
        return GuardResult(
            decision="BLOCK" if blocked else "ALLOW",
            channel="staged_diff",
            blocked=blocked,
            findings=findings,
            redacted_payload="\n".join(redacted_lines),
            latency_ms=latency_ms,
        )

    # ------------------------------------------------------------------
    # Public API: Prompt-Telemetry Export Guard
    # ------------------------------------------------------------------

    def scan_prompt_telemetry(
        self,
        payload: dict[str, Any] | list[Any] | str | bytes,
    ) -> GuardResult:
        """Scan stored serverless prompt-telemetry records before export."""
        t0 = time.perf_counter()

        parsed: Any
        if isinstance(payload, bytes):
            if len(payload) > self.max_payload_bytes:
                return self._fail_closed("prompt_telemetry", "payload_exceeds_max_bytes", t0)
            try:
                parsed = json.loads(payload.decode("utf-8"))
            except Exception:
                return self._fail_closed("prompt_telemetry", "malformed_telemetry_json", t0)
        elif isinstance(payload, str):
            if len(payload.encode("utf-8")) > self.max_payload_bytes:
                return self._fail_closed("prompt_telemetry", "payload_exceeds_max_bytes", t0)
            stripped = payload.strip()
            if stripped.startswith(("{", "[")):
                try:
                    parsed = json.loads(stripped)
                except Exception:
                    return self._fail_closed("prompt_telemetry", "malformed_telemetry_json", t0)
            else:
                parsed = payload
        else:
            try:
                serialized = json.dumps(payload)
            except TypeError:
                return self._fail_closed("prompt_telemetry", "unserializable_telemetry_payload", t0)
            if len(serialized.encode("utf-8")) > self.max_payload_bytes:
                return self._fail_closed("prompt_telemetry", "payload_exceeds_max_bytes", t0)
            parsed = payload

        findings: list[SecretFinding] = []

        def _walk(node: Any, path: str) -> Any:
            if isinstance(node, str):
                matches, red = self._scan_text(node)
                findings.extend(self._to_findings(matches, path))
                return red
            if isinstance(node, list):
                return [_walk(item, f"{path}[{idx}]") for idx, item in enumerate(node)]
            if isinstance(node, dict):
                out: dict[str, Any] = {}
                for k, v in node.items():
                    key_str = str(k)
                    child_path = f"{path}.{key_str}" if path else key_str
                    # Also check dict keys for accidental secret placement
                    k_matches, red_k = self._scan_text(key_str)
                    findings.extend(self._to_findings(k_matches, f"{child_path}<key>"))
                    # If the key name itself looks like a secret field and value is high-entropy string
                    if isinstance(v, str):
                        combined_probe = f"{key_str}={v}"
                        val_matches, red_v = self._scan_text(v)
                        if not val_matches:
                            probe_matches, _ = self._scan_text(combined_probe)
                            for pm in probe_matches:
                                if pm.raw_value == v or pm.raw_value in v:
                                    val_matches.append(pm)
                                    fp = _secret_fingerprint(pm.raw_value)
                                    red_v = red_v.replace(pm.raw_value, _redaction_tag(pm.kind, fp))
                        findings.extend(self._to_findings(val_matches, child_path))
                        out[red_k] = red_v
                    else:
                        out[red_k] = _walk(v, child_path)
                return out
            return node

        redacted = _walk(parsed, "telemetry")
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        blocked = len(findings) > 0
        return GuardResult(
            decision="BLOCK" if blocked else "ALLOW",
            channel="prompt_telemetry",
            blocked=blocked,
            findings=findings,
            redacted_payload=redacted,
            latency_ms=latency_ms,
        )

    def _fail_closed(self, channel: ScanChannel, reason: str, t0: float) -> GuardResult:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        return GuardResult(
            decision="BLOCK",
            channel=channel,
            blocked=True,
            findings=[],
            redacted_payload=f"[BLOCKED:FAIL_CLOSED:{reason}]",
            latency_ms=latency_ms,
            fail_closed_reason=reason,
        )


# ---------------------------------------------------------------------------
# Click CLI subcommand (`arl secret-guard`)
# ---------------------------------------------------------------------------


@click.command("secret-guard")
@click.option("--diff", "diff_path", type=click.Path(exists=True), default=None, help="Staged git diff file to scan.")
@click.option(
    "--telemetry",
    "telemetry_path",
    type=click.Path(exists=True),
    default=None,
    help="Prompt-telemetry JSON file to scan.",
)
@click.option("--canary", "canaries", multiple=True, help="Additional synthetic canary token(s) to enforce.")
@click.option("--json-out", "json_out", is_flag=True, help="Emit full machine-readable JSON GuardResult.")
def secret_guard_command(
    diff_path: str | None,
    telemetry_path: str | None,
    canaries: tuple[str, ...],
    json_out: bool,
) -> None:
    """Fail-closed secret-commit and prompt-telemetry leakage guardrail."""
    if bool(diff_path) == bool(telemetry_path):
        raise click.ClickException("Specify exactly one of --diff or --telemetry.")

    guard = SecretCommitGuard(extra_canaries=canaries)
    if diff_path is not None:
        with open(diff_path, "rb") as fh:
            result = guard.scan_staged_diff(fh.read())
    else:
        assert telemetry_path is not None
        with open(telemetry_path, "rb") as fh:
            result = guard.scan_prompt_telemetry(fh.read())

    if json_out:
        click.echo(result.model_dump_json(indent=2))
    else:
        click.echo(
            f"[{result.decision}] channel={result.channel} findings={len(result.findings)} "
            f"latency_ms={result.latency_ms:.3f}"
        )
        for f in result.findings:
            click.echo(f"  - {f.rule_id} ({f.kind}/{f.encoding}) at {f.location} [{f.fingerprint}]")
        if result.fail_closed_reason:
            click.echo(f"  - fail_closed_reason={result.fail_closed_reason}")

    if result.blocked:
        raise SystemExit(1)
