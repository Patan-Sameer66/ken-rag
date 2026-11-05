"""Chunking value types. `Span` is a chunker's output; P3b assembles spans into `Chunk`s (INTERFACES.md)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

SymbolType = Literal["function", "method", "class", "module", "doc"]


@dataclass(frozen=True)
class Span:
    """A contiguous piece of a file plus what it is. Lines are 1-based and inclusive."""

    text: str
    line_start: int
    line_end: int
    symbol_name: str | None = None
    symbol_type: SymbolType | None = None
    parent_symbol: str | None = None
    signature: str | None = None  # declaration line(s), reused by context headers
    is_fallback: bool = False  # True when produced by line windows because parsing was unavailable/failed
    page_start: int | None = None
    page_end: int | None = None
    cell: int | None = None
    # every definition inside this span: (qualified name, line_start, line_end), e.g. ("Store.get", 2, 4)
    symbols: tuple[tuple[str, int, int], ...] = ()


@dataclass(frozen=True)
class Chunk:
    """An indexable piece of a file (INTERFACES.md). `text` is shown to users; `embed_text` is embedded."""

    chunk_id: str  # sha256(rel_path + chunk_index + chunk_hash)[:32]
    rel_path: str
    language: str | None
    chunk_index: int
    text: str
    embed_text: str
    search_text: str
    chunk_hash: str  # sha256(embed_text)
    line_start: int
    line_end: int
    page_start: int | None
    page_end: int | None
    cell: int | None
    symbol_name: str | None
    symbol_type: SymbolType | None
    parent_symbol: str | None
    is_fallback: bool
    symbols: str = ""  # encode_symbols(Span.symbols): lets find_symbol cite methods inside a whole-class chunk


def encode_symbols(entries: tuple[tuple[str, int, int], ...]) -> str:
    return "\n".join(f"{name}\t{start}\t{end}" for name, start, end in entries)


def decode_symbols(encoded: str | None) -> list[tuple[str, int, int]]:
    out = []
    for line in (encoded or "").split("\n"):
        name, _, rest = line.partition("\t")
        start, _, end = rest.partition("\t")
        if name and start.isdigit() and end.isdigit():
            out.append((name, int(start), int(end)))
    return out


@dataclass(frozen=True)
class ChunkedFile:
    chunks: tuple[Chunk, ...]
    warnings: tuple[str, ...]  # e.g. chunks dropped for possible secrets (no secret values)
    used_fallback: bool


@dataclass(frozen=True)
class Definition:
    """A symbol found in source. Rows are 0-based and inclusive (tree-sitter convention)."""

    name: str
    kind: Literal["function", "class", "namespace"]
    start_row: int
    end_row: int
    signature: str
    doc: str  # first docstring lines (python), "" when none
    children: tuple[Definition, ...] = ()
    owner: str | None = None  # receiver type for methods declared outside their type (Go)
