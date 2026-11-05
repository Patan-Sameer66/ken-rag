"""Regex scan for well-known credential formats. Findings never carry the secret value.

P3b drops every chunk overlapping a finding and records a warning for `ken status`.
All quantifiers are bounded and patterns have no nested repetition, so scanning is linear time.
"""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass

PRIVATE_KEY_MAX_SPAN = 16384
_END = r"(?![A-Za-z0-9])"  # not \b: a key directly followed by "_" must still match
_PEM = r"-----{0} (?:[A-Z0-9]{{1,20}} ){{0,3}}PRIVATE KEY(?: BLOCK)?-----"
_PATTERNS: tuple[tuple[str, str], ...] = (
    ("aws_access_key", r"\b(?:AKIA|ASIA|ABIA|ACCA)[0-9A-Z]{16}" + _END),
    # header only; `_end` extends the finding over the body to the END marker (bounded window search)
    ("private_key", _PEM.format("BEGIN")),
    ("github_token", r"\b(?:gh[pousr]_[A-Za-z0-9]{36,255}|github_pat_[A-Za-z0-9_]{22,255})" + _END),
    ("gitlab_token", r"\bglpat-[A-Za-z0-9_-]{20,255}"),
    ("slack_token", r"\bxox[abposr]-[A-Za-z0-9-]{10,250}|\bxapp-[0-9]-[A-Za-z0-9-]{10,250}"),
    ("anthropic_key", r"\bsk-ant-[A-Za-z0-9_-]{20,250}"),
    ("stripe_key", r"\b[rs]k_live_[0-9A-Za-z]{24,99}" + _END),
    ("openai_key", r"\bsk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_-]{20,250}"),
    ("npm_token", r"\bnpm_[A-Za-z0-9]{36}" + _END),
    ("huggingface_token", r"\bhf_[A-Za-z0-9]{30,64}" + _END),
    ("sendgrid_key", r"\bSG\.[A-Za-z0-9_-]{22}\.[A-Za-z0-9_-]{43}" + _END),
    ("google_api_key", r"\bAIza[0-9A-Za-z_-]{35}" + _END),
)
_COMBINED = re.compile("|".join(f"(?P<{kind}>{rx})" for kind, rx in _PATTERNS))
_PEM_END = re.compile(_PEM.format("END"))


@dataclass(frozen=True)
class SecretFinding:
    kind: str
    line: int  # 1-based line of the match start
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
            end=_end(m, text),
        )
        for m in matches
    )


def _end(match: re.Match[str], text: str) -> int:
    """Private keys cover the body up to the END marker; without one, up to the span bound."""
    if match.lastgroup != "private_key":
        return match.end()
    limit = min(len(text), match.start() + PRIVATE_KEY_MAX_SPAN)
    end_marker = _PEM_END.search(text, match.end(), limit)
    return end_marker.end() if end_marker else limit
