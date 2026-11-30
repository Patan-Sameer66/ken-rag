"""Ingest output contract: what the walker and parsers hand to the chunker."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Kind = Literal["code", "prose", "pdf", "notebook"]


@dataclass(frozen=True)
class SourceFile:
    rel_path: str  # POSIX, relative to the walked root
    abs_path: Path
    language: str | None
    kind: Kind
    text: str  # normalized: LF line endings, no BOM
    content_hash: str  # sha256 hex of `text` (after normalization)
    mtime: float
    pages: tuple[tuple[int, int, int], ...] | None  # (page_no, char_start, char_end), 1-based pages
    cells: tuple[tuple[int, int, int], ...] | None  # (cell_no, line_start, line_end), 1-based, inclusive
