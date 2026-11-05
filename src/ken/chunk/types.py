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
