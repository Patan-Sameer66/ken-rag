"""Search value types (INTERFACES.md). The core returns these; front-ends (CLI, MCP, chat) format them."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class SearchFilters:
    lang: str | None = None
    path_glob: str | None = None
    symbol_type: str | None = None  # function | method | class | module | doc


@dataclass(frozen=True)
class Explain:
    vector_rank: int | None
    fts_rank: int | None
    fused: float
    boosts: tuple[str, ...]


@dataclass(frozen=True)
class SearchResult:
    rel_path: str
    line_start: int
    line_end: int
    page: int | None
    cell: int | None
    symbol_name: str | None
    symbol_type: str | None
    parent_symbol: str | None
    language: str | None
    score: float
    snippet: str
    truncated: bool = False
    explain: Explain | None = None
    page_end: int | None = None  # pdf: last page of the chunk

    @property
    def location(self) -> str:
        """`path:12-40`, `doc.pdf p.3`, `nb.ipynb cell 4` — what a user or agent opens."""
        if self.page is not None:
            if self.page_end is not None and self.page_end != self.page:
                return f"{self.rel_path} p.{self.page}–{self.page_end}"
            return f"{self.rel_path} p.{self.page}"
        if self.cell is not None:
            return f"{self.rel_path} cell {self.cell} (lines {self.line_start}-{self.line_end})"
        return f"{self.rel_path}:{self.line_start}-{self.line_end}"

    @property
    def symbol(self) -> str | None:
        if not self.symbol_name:
            return None
        return f"{self.parent_symbol}.{self.symbol_name}" if self.parent_symbol else self.symbol_name


@dataclass(frozen=True)
class SearchResponse:
    query: str
    results: tuple[SearchResult, ...]
    degraded: bool = False  # True when the vector side was unavailable (keyword-only results)
    stale_files: int = 0
    notes: tuple[str, ...] = field(default_factory=tuple)
    reranked: bool = False  # True only when a cross-encoder actually reordered the results

    def to_json(self) -> dict[str, Any]:
        data = asdict(self)
        for result, raw in zip(self.results, data["results"], strict=True):
            raw["location"] = result.location
            raw["symbol"] = result.symbol
        return data
