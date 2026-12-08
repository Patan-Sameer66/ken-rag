"""Citations: numbered sources the LLM may cite as `[n]`, and a post-check of what it actually cited.

ken renders citations itself (`file:lines symbol`, `doc.pdf p.3-4`, `nb.ipynb cell 4 (...)`); the model only
writes `[n]`. The post-check flags numbers that do not exist and `inline code` identifiers in a citing line
that appear in none of the cited sources (likely hallucinated names). Code (fenced blocks, inline spans),
indexing like `arr[1]` and markdown links `[1](url)` are not citations.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from ken.answer.context import ContextPack
from ken.answer.prompt import NOT_FOUND

# [n] / [1, 3] / [2-4]; not `arr[1]` / `x][1]` (preceded by word char or bracket), not links `[1](url)` / `[1][2]`.
_CITE = re.compile(r"(?<![\w\])\[])\[(\d{1,3}(?:\s*[,–-]\s*\d{1,3})*)\](?![(\[])")
_NUM = re.compile(r"\d{1,3}")
_CODE = re.compile(r"`([^`\n]{1,80})`")
_FENCE = re.compile(r"^\s*(```|~~~)")
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:[.:]{1,2}[A-Za-z_][A-Za-z0-9_]*)*")
_HEADER = re.compile(r"### \[\d+\] (.+?)(?: · .*)?$")
MAX_RANGE = 20


@dataclass(frozen=True)
class Source:
    number: int
    location: str
    symbol: str | None
    body: str  # what the model saw for this source

    @property
    def label(self) -> str:
        return f"{self.location} {self.symbol}" if self.symbol else self.location


@dataclass(frozen=True)
class CitationReport:
    cited: tuple[Source, ...]  # in order of first citation
    invalid: tuple[int, ...]  # [n] with no such source
    unverified: tuple[tuple[int, str], ...]  # (n, identifier) not found in the cited source(s)
    uncited: bool  # the answer cites nothing although sources were given (and did not say "not found")

    @property
    def ok(self) -> bool:
        return not self.invalid and not self.unverified


def sources_from_pack(pack: ContextPack) -> tuple[Source, ...]:
    return tuple(
        Source(number=n, location=_block_location(b.text, b.piece.location), symbol=b.piece.symbol, body=b.body)
        for n, b in enumerate(pack.blocks, start=1)
    )


def check(answer: str, sources: Sequence[Source]) -> CitationReport:
    by_number = {s.number: s for s in sources}
    cited: list[Source] = []
    invalid: list[int] = []
    unverified: list[tuple[int, str]] = []
    for line in _prose_lines(answer):
        line_sources = []
        for n in cited_numbers(_CODE.sub(" ", line)):
            source = by_number.get(n)
            if source is None:
                if n not in invalid:
                    invalid.append(n)
                continue
            line_sources.append(source)
            if source not in cited:
                cited.append(source)
        if not line_sources:
            continue
        for ident in _identifiers(line):
            pair = (line_sources[0].number, ident)
            if not any(_mentions(s.body, ident) for s in line_sources) and pair not in unverified:
                unverified.append(pair)
    return CitationReport(
        cited=tuple(cited),
        invalid=tuple(sorted(invalid)),
        unverified=tuple(unverified),
        uncited=bool(sources) and not cited and not invalid and NOT_FOUND not in answer.lower(),
    )


def cited_numbers(text: str) -> list[int]:
    """Numbers in `[1]`, `[1, 3]`, `[2-4]`, `[1, 3-5]` (ranges expanded, at most MAX_RANGE wide)."""
    out: list[int] = []
    for match in _CITE.finditer(text):
        for item in match.group(1).split(","):
            bounds = [int(n) for n in _NUM.findall(item)]
            if len(bounds) == 2 and 0 < bounds[1] - bounds[0] <= MAX_RANGE:
                bounds = list(range(bounds[0], bounds[1] + 1))
            out.extend(n for n in bounds if n > 0 and n not in out)
    return out


def render_sources(report: CitationReport) -> list[str]:
    return [f"[{s.number}] {s.label}" for s in report.cited]


def render_retrieved(report: CitationReport, sources: Sequence[Source]) -> list[str]:
    """Retrieved sources the answer did not cite: always shown, so an uncited answer can still be checked."""
    return [f"[{s.number}] {s.label}" for s in sources if s not in report.cited]


def _prose_lines(answer: str) -> list[str]:
    """Lines outside fenced code blocks (`x[1]` inside code is indexing, not a citation)."""
    lines, in_fence = [], False
    for line in answer.split("\n"):
        if _FENCE.match(line):
            in_fence = not in_fence
        elif not in_fence:
            lines.append(line)
    return lines


def _identifiers(line: str) -> list[str]:
    found = []
    for code in _CODE.findall(line):
        token = code.strip().removesuffix("()")
        if _IDENT.fullmatch(token) and ("_" in token or "." in token or ":" in token or _camel(token)):
            found.append(token)
    return found


def _camel(token: str) -> bool:
    return any(c.isupper() for c in token[1:]) and any(c.islower() for c in token)


def _mentions(body: str, ident: str) -> bool:
    if ident in body:
        return True
    leaf = re.split(r"[.:]+", ident)[-1]
    return re.search(rf"(?<![A-Za-z0-9_]){re.escape(leaf)}(?![A-Za-z0-9_])", body) is not None


def _block_location(text: str, fallback: str) -> str:
    """The location printed in a context block header (it reflects truncation)."""
    match = _HEADER.match(text.split("\n", 1)[0])
    return match.group(1) if match else fallback
