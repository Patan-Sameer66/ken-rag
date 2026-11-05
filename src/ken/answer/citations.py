"""Citations: numbered sources the LLM may cite as `[n]`, and a post-check of what it actually cited.

ken renders citations itself (`file:lines symbol`, `doc.pdf p.3-4`, `nb.ipynb cell 4 (...)`); the model only
writes `[n]`. The post-check flags numbers that do not exist and `inline code` identifiers in a citing line
that appear in none of the cited sources (likely hallucinated names).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from ken.answer.context import ContextPack

_CITE = re.compile(r"\[(\d{1,3})(?:\s*[,–-]\s*(\d{1,3}))*\]")
_NUM = re.compile(r"\d{1,3}")
_CODE = re.compile(r"`([^`\n]{1,80})`")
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
    uncited: bool  # the answer cites nothing although sources were given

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
    for line in answer.split("\n"):
        line_sources = []
        for n in cited_numbers(line):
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
        uncited=bool(sources) and not cited and not invalid,
    )


def cited_numbers(text: str) -> list[int]:
    """Numbers in `[1]`, `[1, 3]`, `[2-4]` (ranges expanded, at most MAX_RANGE wide)."""
    out: list[int] = []
    for match in _CITE.finditer(text):
        group = match.group(0)
        numbers = [int(n) for n in _NUM.findall(group)]
        ranged = ("-" in group or "–" in group) and len(numbers) == 2
        if ranged and 0 < numbers[1] - numbers[0] <= MAX_RANGE:
            numbers = list(range(numbers[0], numbers[1] + 1))
        out.extend(n for n in numbers if n not in out)
    return out


def render_sources(report: CitationReport) -> list[str]:
    return [f"[{s.number}] {s.label}" for s in report.cited]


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
    leaf = re.split(r"[.:]+", ident)[-1]
    return ident in body or leaf in body


def _block_location(text: str, fallback: str) -> str:
    """The location printed in a context block header (it reflects truncation)."""
    match = _HEADER.match(text.split("\n", 1)[0])
    return match.group(1) if match else fallback
