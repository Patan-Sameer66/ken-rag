"""Regex scan for well-known credential formats. Findings never carry the secret value.

P3b drops every chunk overlapping a finding and records a warning for `ken status`.
Scanning stays linear time: no nested repetition, and every unbounded quantifier is a single character
class with nothing after it that can fail (so a match never backtracks over a long run). Token
patterns run to the end of the token, so a 300-char token is covered whole, not missed or cut short.

Two passes: `_EXACT` (format-exact tokens, every match is a finding) and `_VALIDATED` (looser
shapes - generic `password = "..."` assignments, JWTs - kept only if a check in Python passes). The
validated pass is separate so a rejected match never hides a real token inside it.
"""

from __future__ import annotations

import bisect
import math
import re
import string
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass

PRIVATE_KEY_MAX_SPAN = 16384
_END = r"(?![A-Za-z0-9])"  # not \b: a key directly followed by "_" must still match
_PEM = r"-----{0} (?:[A-Z0-9]{{1,20}} ){{0,3}}PRIVATE KEY(?: BLOCK)?-----"
_ASSIGN = r"[\"']?\s{0,5}(?::|=|:=|=>)\s{0,5}"  # `key = `, `"key": `, `key => `


def _word_start(prefix: str, width: int) -> str:
    """`\\b` + prefix, written prefix-first: sre then finds candidates with a fast literal search, and the
    fixed-width lookbehind rejects a mid-word prefix in O(1). (A leading `\\b` disables the fast search.)"""
    return f"{prefix}(?<!\\w.{{{width}}})"


_PATTERNS: tuple[tuple[str, str], ...] = (
    ("aws_access_key", _word_start("(?:AKIA|ASIA|ABIA|ACCA)", 4) + "[0-9A-Z]{16}" + _END),
    # keyword-anchored: a bare 40-char base64 string is far too common to flag on its own
    (
        "aws_secret_key",
        r"(?i:aws_?secret(?:_?access)?(?:_?key)?)" + _ASSIGN + r"[\"']?[A-Za-z0-9/+]{40}(?![A-Za-z0-9/+=])",
    ),
    # header only; `_end` extends the finding over the body to the END marker (bounded window search)
    ("private_key", _PEM.format("BEGIN")),
    (
        "github_token",
        "(?:"
        + _word_start("gh[pousr]_", 4)
        + "[A-Za-z0-9]{36,}|"
        + _word_start("github_pat_", 11)
        + "[A-Za-z0-9_]{22,})"
        + _END,
    ),
    ("gitlab_token", _word_start("glpat-", 6) + "[A-Za-z0-9_-]{20,}"),
    (
        "slack_token",
        _word_start("xox[abposr]-", 5) + "[A-Za-z0-9-]{10,}|" + _word_start("xapp-", 5) + "[0-9]-[A-Za-z0-9-]{10,}",
    ),
    ("anthropic_key", _word_start("sk-ant-", 7) + "[A-Za-z0-9_-]{20,}"),
    ("stripe_key", _word_start("[rs]k_live_", 8) + "[0-9A-Za-z]{24,}" + _END),
    ("openai_key", _word_start("sk-", 3) + "(?:proj-|svcacct-|admin-)?[A-Za-z0-9_-]{20,}"),
    ("npm_token", _word_start("npm_", 4) + "[A-Za-z0-9]{36}" + _END),
    ("huggingface_token", _word_start("hf_", 3) + "[A-Za-z0-9]{30,}" + _END),
    ("sendgrid_key", _word_start(r"SG\.", 3) + r"[A-Za-z0-9_-]{22}\.[A-Za-z0-9_-]{43}" + _END),
    ("google_api_key", _word_start("AIza", 4) + "[0-9A-Za-z_-]{35}" + _END),
)
# One regex per kind: each has a literal prefix, so sre skips ahead with a fast prefix search (a single
# alternation of all kinds tries every branch at every position: ~10x slower on large files).
_EXACT: tuple[tuple[str, re.Pattern[str]], ...] = tuple((kind, re.compile(rx)) for kind, rx in _PATTERNS)
_PEM_END = re.compile(_PEM.format("END"))

# `password = "..."` style: quoted value required; every quantifier bounded.
_GENERIC = re.compile(
    r"(?P<key>(?i:password|passwd|secret|api_?key|apikey|token)[A-Za-z0-9_]{0,30})"
    + _ASSIGN
    + r"[\"'](?P<value>[^\"'\s\\]{8,128})[\"']"
)
# Open-ended runs separated by literal dots: once started the match always succeeds (no backtracking);
# `_jwt_ok` then checks the three-segment shape.
_JWT = re.compile(_word_start("eyJ", 3) + r"[A-Za-z0-9_-]*(?:\.[A-Za-z0-9_-]*){0,2}")
MIN_GENERIC_ENTROPY = 3.0  # bits/char; 8 distinct chars = 3.0
MIN_JWT_SEGMENT = 10
_PLACEHOLDER_MARKERS = (
    "xxx", "***", "...", "changeme", "change_me", "change-me", "placeholder", "example", "your_", "your-",
    "dummy", "redacted", "replace", "todo", "fixme", "<", ">", "{{", "}}", "${", "%(", "#{", "://",
)  # fmt: skip
_PLACEHOLDER = re.compile("|".join(map(re.escape, _PLACEHOLDER_MARKERS)), re.IGNORECASE)
_CHAR_CLASSES = (frozenset(string.ascii_lowercase), frozenset(string.ascii_uppercase), frozenset(string.digits))
_ALNUM_SEP = frozenset(string.ascii_letters + string.digits + "_-.")  # separators are not a "symbol" class
_NON_SECRET_KEY_SUFFIXES = (
    "url", "uri", "path", "file", "name", "field", "type", "prefix", "header", "env", "var", "endpoint",
    "len", "length", "regex", "pattern", "id",
)  # fmt: skip

_Span = tuple[str, int, int]  # (kind, start, end)
_Check = Callable[[re.Match[str]], bool]


@dataclass(frozen=True)
class SecretFinding:
    kind: str
    line: int  # 1-based line of the match start
    start: int  # char offset into the scanned text
    end: int  # exclusive


def scan_secrets(text: str) -> tuple[SecretFinding, ...]:
    """All credential-looking matches in `text`, in order of appearance."""
    spans = _exact_spans(text)
    spans.extend(_validated_spans(text, spans))
    if not spans:
        return ()
    spans.sort(key=lambda s: (s[1], s[2]))
    newlines = [i for i, ch in enumerate(text) if ch == "\n"]
    return tuple(
        SecretFinding(kind=kind, line=bisect.bisect_left(newlines, start) + 1, start=start, end=end)
        for kind, start, end in spans
    )


def looks_random(value: str) -> bool:
    """High-entropy, mixed-class, not an obvious placeholder (`changeme`, `${VAR}`, `<token>`, `xxx`)."""
    if len(value) < 8 or value[0] in "$%" or _PLACEHOLDER.search(value):
        return False
    chars = set(value)
    classes = sum(bool(chars & group) for group in _CHAR_CLASSES) + bool(chars - _ALNUM_SEP)
    return classes >= 2 and _entropy(value) >= MIN_GENERIC_ENTROPY


def _exact_spans(text: str) -> list[_Span]:
    """Leftmost match wins, ties go to the earlier kind in `_PATTERNS`, scanning resumes after the match
    (same result as one alternation, e.g. `sk-ant-...` is anthropic, not also openai)."""
    raw = sorted(
        (m.start(), order, m.end(), kind, m)
        for order, (kind, pattern) in enumerate(_EXACT)
        for m in pattern.finditer(text)
    )
    spans: list[_Span] = []
    resume = 0
    for start, _order, end, kind, match in raw:
        if start >= resume:
            spans.append((kind, start, _end(kind, match, text)))
            resume = end
    return spans


def _end(kind: str, match: re.Match[str], text: str) -> int:
    """Private keys cover the body up to the END marker; without one, up to the span bound."""
    if kind != "private_key":
        return match.end()
    limit = min(len(text), match.start() + PRIVATE_KEY_MAX_SPAN)
    end_marker = _PEM_END.search(text, match.end(), limit)
    return end_marker.end() if end_marker else limit


def _validated_spans(text: str, exact: list[_Span]) -> list[_Span]:
    """Generic/JWT matches that pass their check and do not overlap an exact-format finding."""
    starts = [start for _, start, _ in exact]  # finditer order: sorted
    max_ends = list(_running_max(end for _, _, end in exact))  # private-key spans may overlap later ones
    found: list[_Span] = []
    for kind, pattern, check in _VALIDATED:
        for match in pattern.finditer(text):
            if check(match) and not _overlaps(match.start(), match.end(), starts, max_ends):
                found.append((kind, match.start(), match.end()))
    return found


def _running_max(values: Iterable[int]) -> Iterator[int]:
    best = -1
    for value in values:
        best = max(best, value)
        yield best


def _overlaps(start: int, end: int, starts: list[int], max_ends: list[int]) -> bool:
    """Some exact span begins before `end` and ends after `start` (O(log n))."""
    before = bisect.bisect_left(starts, end)
    return before > 0 and max_ends[before - 1] > start


def _generic_ok(match: re.Match[str]) -> bool:
    key = match.group("key").lower()
    return not key.endswith(_NON_SECRET_KEY_SUFFIXES) and looks_random(match.group("value"))


def _jwt_ok(match: re.Match[str]) -> bool:
    parts = match.group().split(".")
    if len(parts) != 3 or not parts[1].startswith("eyJ") or not parts[2]:
        return False
    return min(len(parts[0]), len(parts[1])) >= MIN_JWT_SEGMENT


def _entropy(value: str) -> float:
    total = len(value)
    return -sum(n / total * math.log2(n / total) for n in Counter(value).values())


_VALIDATED: tuple[tuple[str, re.Pattern[str], _Check], ...] = (
    ("generic_secret", _GENERIC, _generic_ok),
    ("jwt", _JWT, _jwt_ok),
)
