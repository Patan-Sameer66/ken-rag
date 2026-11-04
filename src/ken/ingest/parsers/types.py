"""Parser output shared by all per-type parsers."""

from __future__ import annotations

from dataclasses import dataclass

from ken.ingest.types import Kind


@dataclass(frozen=True)
class Parsed:
    text: str  # normalized LF
    kind: Kind
    language: str | None
    pages: tuple[tuple[int, int, int], ...] | None = None
    cells: tuple[tuple[int, int, int], ...] | None = None
