"""Per-type parsers: bytes -> Parsed. `detect()` decides which files are indexable at all."""

from __future__ import annotations

from ken.errors import ParseError
from ken.ingest.parsers.languages import detect
from ken.ingest.parsers.notebook import parse_notebook
from ken.ingest.parsers.pdf import parse_pdf
from ken.ingest.parsers.text import parse_text
from ken.ingest.parsers.types import Parsed

__all__ = ["Parsed", "detect", "parse"]


def parse(rel_path: str, data: bytes) -> Parsed:
    """Parse file bytes. Raises ParseError for unsupported or unreadable files."""
    detected = detect(rel_path)
    if detected is None:
        raise ParseError(f"{rel_path}: unsupported file type", "The file is skipped.")
    kind, language = detected
    if kind == "pdf":
        return parse_pdf(rel_path, data)
    if kind == "notebook":
        return parse_notebook(rel_path, data)
    return parse_text(rel_path, data, kind, language)
