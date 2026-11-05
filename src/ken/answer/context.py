"""Context builder for `ken ask` / `ken chat`: small-to-big expansion under a hard token budget.

Retrieval returns symbol-sized chunks. The LLM gets each chunk's full lines plus, budget permitting, an
outline of what encloses it (the parent class's members, or the file's top-level definitions).
Packing is greedy in rank order: chunks first (truncated by lines if needed), outlines second. The
rendered context never exceeds the budget under ken's conservative token estimate.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ken.chunk.types import decode_symbols
from ken.models.tokens import estimate_tokens
from ken.search.types import SearchResult
from ken.store.db import Index, sql_string

BLOCK_SEPARATOR = "\n\n"
MIN_TRUNCATED_LINES = 3  # a chunk cut below this is not worth sending
MAX_OUTLINE_ENTRIES = 40
OUTLINE_LINE_CHARS = 120
_ESTIMATE_KIND = "code"  # the more conservative estimate, used for all text


@dataclass(frozen=True)
class ContextPiece:
    """One retrieved chunk, ready to pack (rank order = list order)."""

    rel_path: str
    location: str  # "path:12-40" / "doc.pdf p.3" / "nb.ipynb cell 4 (...)"
    line_start: int
    line_end: int
    symbol: str | None
    language: str | None
    body: str  # full chunk lines (not the trimmed search snippet)
    outline: str = ""  # enclosing class / file outline; "" = none


@dataclass(frozen=True)
class ContextBlock:
    piece: ContextPiece
    body: str  # what was sent (== piece.body unless truncated)
    text: str  # rendered block as sent to the LLM
    truncated: bool
    with_outline: bool


@dataclass(frozen=True)
class ContextPack:
    blocks: tuple[ContextBlock, ...]
    budget: int
    dropped: int  # pieces that did not fit at all

    def render(self) -> str:
        return BLOCK_SEPARATOR.join(b.text for b in self.blocks)

    @property
    def tokens(self) -> int:
        return count_tokens(self.render())


def count_tokens(text: str) -> int:
    return estimate_tokens(text, _ESTIMATE_KIND)


def context_budget(num_ctx: int, answer_reserve: int, overhead_tokens: int) -> int:
    """Tokens left for retrieved context: window - answer reserve - prompt/question overhead."""
    return max(0, num_ctx - answer_reserve - overhead_tokens)


# -- packing (pure) -----------------------------------------------------------------------------


def pack(pieces: Sequence[ContextPiece], budget: int) -> ContextPack:
    accepted: list[ContextBlock] = []
    dropped = 0
    for piece in _unique(pieces):
        block = _fit(len(accepted) + 1, piece, accepted, budget)
        if block is None:
            dropped += 1
        else:
            accepted.append(block)
    for i, block in enumerate(accepted):  # second pass: outlines, best-ranked first
        if block.piece.outline and not block.truncated:
            upgraded = _block(i + 1, block.piece, block.body, truncated=False, outline=True)
            if _total([*accepted[:i], upgraded, *accepted[i + 1 :]]) <= budget:
                accepted[i] = upgraded
    return ContextPack(blocks=tuple(accepted), budget=budget, dropped=dropped)


def _fit(number: int, piece: ContextPiece, accepted: list[ContextBlock], budget: int) -> ContextBlock | None:
    full = _block(number, piece, piece.body, truncated=False, outline=False)
    if _total([*accepted, full]) <= budget:
        return full
    lines = piece.body.split("\n")
    low, high, best = MIN_TRUNCATED_LINES, len(lines) - 1, None
    while low <= high:  # most lines that still fit
        mid = (low + high) // 2
        trial = _block(number, piece, "\n".join(lines[:mid]), truncated=True, outline=False)
        if _total([*accepted, trial]) <= budget:
            best, low = trial, mid + 1
        else:
            high = mid - 1
    return best


def _block(number: int, piece: ContextPiece, body: str, *, truncated: bool, outline: bool) -> ContextBlock:
    location = _location(piece, body, truncated)
    parts = [f"### [{number}] {location}" + (f" · {piece.symbol}" if piece.symbol else "")]
    if outline:
        parts.append(piece.outline)
    tail = "\n… (truncated)" if truncated else ""
    parts.append(f"```{piece.language or ''}\n{body}{tail}\n```")
    return ContextBlock(piece=piece, body=body, text="\n".join(parts), truncated=truncated, with_outline=outline)


def split_merged(symbols: Sequence[tuple[str, int, int]]) -> list[tuple[str, int, int]]:
    """Merged tiny siblings are stored as "a, b, c" (one span): one entry per name."""
    return [(name, start, end) for joined, start, end in symbols for name in joined.split(", ") if name]


def _location(piece: ContextPiece, body: str, truncated: bool) -> str:
    """Cite the lines actually sent: a truncated `path:12-40` becomes `path:12-25`."""
    plain = f"{piece.rel_path}:{piece.line_start}-{piece.line_end}"
    if not truncated or piece.location != plain:
        return piece.location
    return f"{piece.rel_path}:{piece.line_start}-{piece.line_start + body.count(chr(10))}"


def _total(blocks: Sequence[ContextBlock]) -> int:
    return count_tokens(BLOCK_SEPARATOR.join(b.text for b in blocks))


def _unique(pieces: Sequence[ContextPiece]) -> list[ContextPiece]:
    """Drop pieces whose lines are already covered by a better-ranked piece of the same file."""
    kept: list[ContextPiece] = []
    for piece in pieces:
        if not any(
            k.rel_path == piece.rel_path and k.line_start <= piece.line_start and piece.line_end <= k.line_end
            for k in kept
        ):
            kept.append(piece)
    return kept


# -- small-to-big (index) -------------------------------------------------------------------------


def build_context(index: Index, results: Sequence[SearchResult], budget: int) -> ContextPack:
    files: dict[str, _FileView] = {}
    pieces = []
    for result in results:
        if result.rel_path not in files:
            files[result.rel_path] = _FileView.load(index, result.rel_path)
        pieces.append(files[result.rel_path].piece(result))
    return pack(pieces, budget)


@dataclass(frozen=True)
class _FileView:
    lines: dict[int, str]  # 1-based line -> text, from the indexed chunks (never re-read from disk)
    symbols: tuple[tuple[str, int, int], ...]

    @classmethod
    def load(cls, index: Index, rel_path: str) -> _FileView:
        rows: list[dict[str, Any]] = (
            index.table.search()
            .where(f"rel_path = {sql_string(rel_path)}")
            .select(["text", "line_start", "line_end", "symbols"])
            .limit(None)
            .to_list()
        )
        lines: dict[int, str] = {}
        symbols: set[tuple[str, int, int]] = set()
        for row in sorted(rows, key=lambda r: r["line_start"]):
            count = row["line_end"] - row["line_start"] + 1  # a trailing "\n" must not invent a line
            for offset, text in enumerate(row["text"].split("\n")[:count]):
                lines.setdefault(row["line_start"] + offset, text)
            symbols.update(split_merged(decode_symbols(row.get("symbols"))))
        return cls(lines=lines, symbols=tuple(sorted(symbols, key=lambda s: (s[1], s[0]))))

    def piece(self, result: SearchResult) -> ContextPiece:
        span = range(result.line_start, result.line_end + 1)
        known = all(n in self.lines for n in span)  # pdf lines are global too: pages expand as well
        return ContextPiece(
            rel_path=result.rel_path,
            location=result.location,
            line_start=result.line_start,
            line_end=result.line_end,
            symbol=result.symbol,
            language=result.language,
            body="\n".join(self.lines[n] for n in span) if known else result.snippet,
            outline=self._outline(result),
        )

    def _outline(self, result: SearchResult) -> str:
        if result.page is not None or result.symbol_type == "doc":
            return ""
        parent = result.parent_symbol
        if parent:
            entries = [s for s in self.symbols if s[0] == parent or s[0].startswith(parent + ".")]
            title = f"Outline of {parent}:"
        else:
            entries = [s for s in self.symbols if "." not in s[0]]
            title = f"Outline of {result.rel_path}:"
        if len(entries) < 2:  # an outline of just the chunk itself adds nothing
            return ""
        hit = next((i for i, s in enumerate(entries) if s[1] == result.line_start), 0)
        first = max(0, min(hit - MAX_OUTLINE_ENTRIES // 2, len(entries) - MAX_OUTLINE_ENTRIES))
        window = entries[first : first + MAX_OUTLINE_ENTRIES]  # always keeps the hit's own entry
        rows = [self._outline_row(s, result) for s in window]
        if first:
            rows.insert(0, f"  … {first} earlier")
        if first + len(window) < len(entries):
            rows.append(f"  … {len(entries) - first - len(window)} more")
        return "\n".join([title, *rows])

    def _outline_row(self, symbol: tuple[str, int, int], result: SearchResult) -> str:
        name, start, _ = symbol
        source = self.lines.get(start, name).strip()[:OUTLINE_LINE_CHARS]
        marker = "→" if start == result.line_start else " "
        return f" {marker}L{start}: {source}"
