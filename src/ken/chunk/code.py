"""Code chunking: definitions -> spans (module header, classes, methods, split/merge under a token cap)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import replace

from ken.chunk.py_ast import extract_python_definitions
from ken.chunk.treesitter import extract_definitions, has_syntax_errors
from ken.chunk.types import Definition, Span, SymbolType
from ken.chunk.window import window_spans
from ken.log import get_logger
from ken.models.tokens import estimate_tokens, max_chars_for

SMALL_SYMBOL_TOKENS = 48  # adjacent definitions this small are merged so they do not flood results
MERGE_GAP_LINES = 3
MAX_MERGED_SYMBOLS = 3
SPLIT_MARKER = "    ..."

_log = get_logger("chunk.code")


def chunk_code(
    text: str,
    language: str | None,
    cap_tokens: int,
    *,
    strategy: str = "treesitter",
    first_line: int = 1,
) -> list[Span]:
    """Spans for one code file (or notebook cell). Line numbers start at `first_line`."""
    lines = text.split("\n")
    if strategy == "window":
        return window_spans(lines, cap_tokens, first_line=first_line, is_fallback=False)
    definitions = _definitions(text, language)
    if definitions is None:
        return window_spans(lines, cap_tokens, first_line=first_line, is_fallback=True)
    spans = _Builder(lines, cap_tokens, first_line).build(definitions)
    return _merge_small(spans, lines, cap_tokens, first_line)


def _definitions(text: str, language: str | None) -> tuple[Definition, ...] | None:
    try:
        definitions = extract_definitions(text, language)
        if language == "python" and definitions is not None and has_syntax_errors(text, language):
            return extract_python_definitions(text) or definitions
        return definitions
    except Exception as exc:  # grammar crash must never stop indexing; fall back to line windows
        _log.warning("tree-sitter failed for %s: %s", language, exc)
        return None


class _Builder:
    def __init__(self, lines: Sequence[str], cap: int, first_line: int) -> None:
        self.lines = lines
        self.cap = cap
        self.offset = first_line - 1

    def build(self, definitions: Sequence[Definition]) -> list[Span]:
        spans = self.residual(0, len(self.lines) - 1, definitions, name=None, symbol_type="module", signature=None)
        for definition in definitions:
            spans.extend(self.emit(definition, parent=None, parent_kind=None))
        return sorted(spans, key=lambda s: (s.line_start, s.line_end))

    def emit(self, d: Definition, parent: str | None, parent_kind: str | None, prefix: str = "") -> list[Span]:
        symbol_type = _symbol_type(d, parent_kind)
        owner = d.owner or parent
        qualified = _qualified(d, prefix)
        own = (self.entry(d, qualified),)
        text = self.rows(d.start_row, d.end_row)
        too_big = estimate_tokens(text, "code") > self.cap
        if d.kind != "function" and d.children and too_big:
            residual = self.residual(d.start_row, d.end_row, d.children, d.name, symbol_type, d.signature, owner)
            spans = [replace(s, symbols=own) for s in residual if not _only_signature(s.text, d.signature)]
            for child in d.children:
                spans.extend(self.emit(child, parent=d.name, parent_kind=d.kind, prefix=qualified))
            return spans
        if too_big:
            return [replace(part, symbols=own) for part in self.split(d, symbol_type, owner)]
        span = self.span(text, d.start_row, d.end_row, d.name, symbol_type, owner, d.signature)
        return [replace(span, symbols=tuple(self.entries(d, qualified)))]

    def entry(self, d: Definition, qualified: str) -> tuple[str, int, int]:
        return (qualified, self.offset + d.start_row + 1, self.offset + d.end_row + 1)

    def entries(self, d: Definition, qualified: str) -> list[tuple[str, int, int]]:
        """The definition and everything nested in it, so a whole-class chunk still names its methods."""
        out = [self.entry(d, qualified)]
        for child in d.children:
            out.extend(self.entries(child, _qualified(child, qualified)))
        return out

    def split(self, d: Definition, symbol_type: SymbolType, owner: str | None) -> list[Span]:
        header = "\n".join(part for part in (d.signature, d.doc) if part)
        header = header[: max_chars_for(self.cap // 4, "code")]  # repeated header never crowds out the body
        budget = max(1, self.cap - estimate_tokens(header + "\n" + SPLIT_MARKER, "code"))
        rows = self.lines[d.start_row : d.end_row + 1]
        parts = window_spans(rows, budget, first_line=self.offset + d.start_row + 1, is_fallback=False)
        out = []
        for index, part in enumerate(parts):
            body = part.text if index == 0 or not header else f"{header}\n{SPLIT_MARKER}\n{part.text}"
            out.append(
                Span(body, part.line_start, part.line_end, d.name, symbol_type, owner, d.signature or None)
            )
        return out

    def residual(
        self,
        start: int,
        end: int,
        children: Iterable[Definition],
        name: str | None,
        symbol_type: SymbolType,
        signature: str | None,
        parent: str | None = None,
    ) -> list[Span]:
        """Lines of [start, end] not covered by `children`: module header or a class's own lines."""
        covered = {row for c in children for row in range(c.start_row, c.end_row + 1)}
        runs = _runs([r for r in range(start, end + 1) if r not in covered], self.lines)
        out: list[Span] = []
        for group in _group_runs(runs, self.lines, self.cap, covered):
            first, last = group[0][0], group[-1][-1]
            text = "\n".join("\n".join(self.lines[r] for r in run) for run in group)
            if estimate_tokens(text, "code") <= self.cap:
                out.append(self.span(text, first, last, name, symbol_type, parent, signature))
                continue
            for run in group:  # one oversized run: window it
                windows = window_spans(
                    [self.lines[r] for r in run], self.cap, first_line=self.offset + run[0] + 1, is_fallback=False
                )
                out.extend(
                    Span(w.text, w.line_start, w.line_end, name, symbol_type, parent, signature) for w in windows
                )
        return out

    def rows(self, start: int, end: int) -> str:
        return "\n".join(self.lines[start : end + 1])

    def span(
        self,
        text: str,
        start: int,
        end: int,
        name: str | None,
        symbol_type: SymbolType,
        parent: str | None,
        signature: str | None,
    ) -> Span:
        return Span(text, self.offset + start + 1, self.offset + end + 1, name, symbol_type, parent, signature or None)


def _qualified(d: Definition, prefix: str) -> str:
    if prefix:
        return f"{prefix}.{d.name}"
    return f"{d.owner}.{d.name}" if d.owner else d.name


def _only_signature(text: str, signature: str) -> bool:
    """A split container's leftover lines that add nothing beyond `class X:` / closing braces."""
    noise = {"", "{", "}", "};", "end"}
    sig_lines = {line.strip() for line in signature.split("\n")}
    return all(line.strip() in noise or line.strip() in sig_lines for line in text.split("\n"))


def _symbol_type(d: Definition, parent_kind: str | None) -> SymbolType:
    if d.kind == "class":
        return "class"
    if d.kind == "namespace":
        return "module"
    return "method" if parent_kind == "class" or d.owner else "function"


def _runs(rows: list[int], lines: Sequence[str]) -> list[list[int]]:
    """Consecutive rows, trimmed of blank edges; blank-only runs dropped."""
    runs: list[list[int]] = []
    for row in rows:
        if runs and row == runs[-1][-1] + 1:
            runs[-1].append(row)
        else:
            runs.append([row])
    trimmed = []
    for run in runs:
        kept = [r for r in run if lines[r].strip()]
        if kept:
            trimmed.append(run[run.index(kept[0]) : run.index(kept[-1]) + 1])
    return trimmed


def _group_runs(
    runs: list[list[int]], lines: Sequence[str], cap: int, covered: set[int]
) -> list[list[list[int]]]:
    """Join runs separated only by blank lines, so a group's line range never spans another symbol."""
    groups: list[list[list[int]]] = []
    used = 0
    for run in runs:
        cost = estimate_tokens("\n".join(lines[r] for r in run), "code")
        adjacent = bool(groups) and not any(r in covered for r in range(groups[-1][-1][-1] + 1, run[0]))
        if adjacent and used + cost <= cap:
            groups[-1].append(run)
            used += cost
        else:
            groups.append([run])
            used = cost
    return groups


def _merge_small(spans: list[Span], lines: Sequence[str], cap: int, first_line: int) -> list[Span]:
    merged: list[Span] = []
    for span in spans:
        prev = merged[-1] if merged else None
        if prev is not None and _mergeable(prev, span, cap, lines, first_line):
            text = "\n".join(lines[prev.line_start - first_line : span.line_end - first_line + 1])
            merged[-1] = Span(
                text,
                prev.line_start,
                span.line_end,
                f"{prev.symbol_name}, {span.symbol_name}",
                prev.symbol_type,
                prev.parent_symbol,
                prev.signature,
                symbols=prev.symbols + span.symbols,
            )
        else:
            merged.append(span)
    return merged


def _mergeable(a: Span, b: Span, cap: int, lines: Sequence[str], first_line: int) -> bool:
    if a.symbol_type not in ("function", "method") or a.symbol_type != b.symbol_type:
        return False
    if a.parent_symbol != b.parent_symbol or b.line_start - a.line_end > MERGE_GAP_LINES:
        return False
    gap = lines[a.line_end - first_line + 1 : b.line_start - first_line]
    if any(line.strip() for line in gap):  # never swallow code/comments that belong to another span
        return False
    names = (a.symbol_name or "").count(", ") + 1
    if names >= MAX_MERGED_SYMBOLS:
        return False
    small_b = estimate_tokens(b.text, "code") <= SMALL_SYMBOL_TOKENS
    small_a = estimate_tokens(a.text, "code") <= SMALL_SYMBOL_TOKENS * names
    return small_a and small_b and estimate_tokens(a.text + b.text, "code") <= cap
