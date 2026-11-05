"""Prose chunking: headers -> paragraphs -> sentences, packed under a token cap with overlap."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from ken.chunk.types import Span
from ken.chunk.window import window_spans
from ken.models.tokens import estimate_tokens, max_chars_for

HEADING = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
FENCE = re.compile(r"^\s{0,3}(```|~~~)")
SENTENCE_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+")
MIN_SECTION_FILL = 0.25  # a new heading starts a new chunk once the current one is this full


@dataclass(frozen=True)
class _Unit:
    text: str
    line_start: int
    line_end: int
    tokens: int
    heading: str | None  # section heading in effect
    block: int  # units of one paragraph share a block id (joined with spaces, not blank lines)
    is_heading: bool = False


def prose_spans(text: str, cap_tokens: int, *, overlap: float = 0.12, first_line: int = 1) -> list[Span]:
    units = _units(text.split("\n"), cap_tokens, first_line)
    return _pack(units, cap_tokens, overlap)


def _units(lines: Sequence[str], cap: int, first_line: int) -> list[_Unit]:
    units: list[_Unit] = []
    heading: str | None = None
    block: list[int] = []  # row indexes of the current paragraph / fenced block
    in_fence = False
    for row, line in enumerate(lines):
        if FENCE.match(line):
            block.append(row)
            if in_fence:
                units.extend(_block_units(lines, block, cap, first_line, heading, len(units)))
                block = []
            in_fence = not in_fence
            continue
        if in_fence:
            block.append(row)
            continue
        match = HEADING.match(line)
        if match or not line.strip():
            units.extend(_block_units(lines, block, cap, first_line, heading, len(units)))
            block = []
            if match:
                heading = match.group(2).strip()
                tokens = estimate_tokens(line)
                units.append(_Unit(line.strip(), first_line + row, first_line + row, tokens, heading, -row - 1, True))
            continue
        block.append(row)
    units.extend(_block_units(lines, block, cap, first_line, heading, len(units)))
    return units


def _block_units(
    lines: Sequence[str], rows: list[int], cap: int, first_line: int, heading: str | None, block_id: int
) -> list[_Unit]:
    if not rows:
        return []
    text = "\n".join(lines[r] for r in rows).strip("\n")
    tokens = estimate_tokens(text)
    if tokens <= cap:
        return [_Unit(text, first_line + rows[0], first_line + rows[-1], tokens, heading, block_id)]
    if FENCE.match(lines[rows[0]]):  # oversized code block: split by lines, keep its newlines
        windows = window_spans(
            [lines[r] for r in rows], cap, first_line=first_line + rows[0], is_fallback=False, overlap=0.0
        )
        return [
            _Unit(w.text, w.line_start, w.line_end, estimate_tokens(w.text), heading, block_id + i)
            for i, w in enumerate(windows)
        ]
    out = []
    for piece, offset in _sentences(text, cap):
        start = first_line + rows[0] + text.count("\n", 0, offset)
        end = start + piece.count("\n")
        out.append(_Unit(piece, start, end, estimate_tokens(piece), heading, block_id))
    return out


def _sentences(text: str, cap: int) -> list[tuple[str, int]]:
    """(sentence, char offset) pairs; a single sentence over the cap is hard-split on whitespace."""
    pieces: list[tuple[str, int]] = []
    start = 0
    for match in SENTENCE_END.finditer(text):
        pieces.append((text[start : match.start()].strip(), start))
        start = match.end()
    pieces.append((text[start:].strip(), start))
    out: list[tuple[str, int]] = []
    limit = max(1, max_chars_for(cap))
    for sentence, offset in pieces:
        if not sentence:
            continue
        while len(sentence) > limit:
            cut = sentence.rfind(" ", 0, limit)
            cut = cut if cut > limit // 2 else limit
            out.append((sentence[:cut].strip(), offset))
            offset += cut
            sentence = sentence[cut:].strip()
        if sentence:
            out.append((sentence, offset))
    return out


def _pack(units: list[_Unit], cap: int, overlap: float) -> list[Span]:
    spans: list[Span] = []
    current: list[_Unit] = []
    used = 0
    for unit in units:
        starts_section = unit.is_heading and used >= cap * MIN_SECTION_FILL
        if current and (starts_section or used + _cost(unit) > cap):
            spans.append(_span(current))
            current = [] if starts_section else _overlap_tail(current, cap * overlap)
            while current and sum(_cost(u) for u in current) + _cost(unit) > cap:
                current.pop(0)  # overlap must never push a chunk over the cap
            used = sum(_cost(u) for u in current)
        current.append(unit)
        used += _cost(unit)
    if current and not all(u.is_heading for u in current):
        spans.append(_span(current))
    return spans


def _overlap_tail(units: list[_Unit], budget: float) -> list[_Unit]:
    tail: list[_Unit] = []
    used = 0
    for unit in reversed(units):
        if unit.is_heading or used + _cost(unit) > budget:
            break
        tail.insert(0, unit)
        used += _cost(unit)
    return tail if len(tail) < len(units) else []


def _span(units: list[_Unit]) -> Span:
    parts: list[str] = []
    for prev, unit in zip([None, *units[:-1]], units, strict=True):
        if prev is not None:
            parts.append(" " if prev.block == unit.block else "\n\n")
        parts.append(unit.text)
    return Span(
        text="".join(parts),
        line_start=units[0].line_start,
        line_end=max(u.line_end for u in units),
        symbol_name=units[0].heading,
        symbol_type="doc",
    )


def _cost(unit: _Unit) -> int:
    """Unit tokens plus one for the separator it adds when joined into a chunk."""
    return unit.tokens + 1
