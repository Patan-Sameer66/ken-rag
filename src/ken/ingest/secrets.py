"""Regex scan for well-known credential formats. Findings never carry the secret value.

P3b drops every chunk overlapping a finding and records a warning for `ken status`.
All quantifiers are bounded and patterns have no nested repetition, so scanning is linear time.
"""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass

_PATTERNS: tuple[tuple[str, str], ...] = (
    ("aws_access_key", r"\b(?:AKIA|ASIA|ABIA|ACCA)[0-9A-Z]{16}\b"),
    ("private_key", r"-----BEGIN (?:[A-Z0-9]{1,20} ){0,3}PRIVATE KEY(?: BLOCK)?-----"),
    ("github_token", r"\b(?:gh[pousr]_[A-Za-z0-9]{36,255}|github_pat_[A-Za-z0-9_]{22,255})\b"),
    ("slack_token", r"\bxox[abposr]-[A-Za-z0-9-]{10,250}"),
    ("anthropic_key", r"\bsk-ant-[A-Za-z0-9_-]{20,250}"),
    ("stripe_key", r"\b[rs]k_live_[0-9A-Za-z]{24,99}\b"),
    ("openai_key", r"\bsk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_-]{20,250}"),
    ("google_api_key", r"\bAIza[0-9A-Za-z_-]{35}\b"),
)
_COMBINED = re.compile("|".join(f"(?P<{kind}>{rx})" for kind, rx in _PATTERNS))


@dataclass(frozen=True)
class SecretFinding:
    kind: str
    line: int  # 1-based
    start: int  # char offset into the scanned text
    end: int  # exclusive


def scan_secrets(text: str) -> tuple[SecretFinding, ...]:
    """All credential-looking matches in `text`, in order of appearance."""
    matches = list(_COMBINED.finditer(text))
    if not matches:
        return ()
    newlines = [i for i, ch in enumerate(text) if ch == "\n"]
    return tuple(
        SecretFinding(
            kind=m.lastgroup or "unknown",
            line=bisect.bisect_left(newlines, m.start()) + 1,
            start=m.start(),
            end=m.end(),
        )
        for m in matches
    )
