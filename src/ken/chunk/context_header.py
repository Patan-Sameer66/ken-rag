"""Contextual chunk headers: file, symbol, signature and relevant imports prepended to embedded text only."""

from __future__ import annotations

import re

from ken.chunk.identifiers import IDENTIFIER
from ken.chunk.types import Span
from ken.models.tokens import max_chars_for

HEADER_RESERVE_TOKENS = 80  # chunkers get cap - reserve when headers are on
MAX_IMPORT_LINES = 5
IMPORT_SCAN_LINES = 200
_IMPORT = re.compile(r"^\s*(import|from|use|using|require|#include|package)\b")


def file_imports(text: str) -> tuple[str, ...]:
    """Import-like lines near the top of a file (language-agnostic, cheap)."""
    lines = text.split("\n", IMPORT_SCAN_LINES)[:IMPORT_SCAN_LINES]
    return tuple(line.strip() for line in lines if _IMPORT.match(line))


def relevant_imports(imports: tuple[str, ...], chunk_text: str) -> list[str]:
    """Imports whose bound names appear in the chunk."""
    used = {m.group(0).split(".")[0] for m in IDENTIFIER.finditer(chunk_text)}
    picked: list[str] = []
    for line in imports:
        names = {m.group(0).split(".")[-1] for m in IDENTIFIER.finditer(line)} - {
            "import", "from", "use", "using", "require", "include", "package", "as",
        }
        if names & used:
            picked.append(line)
        if len(picked) == MAX_IMPORT_LINES:
            break
    return picked


def build_header(rel_path: str, language: str | None, span: Span, imports: tuple[str, ...]) -> str:
    lines = [f"File: {rel_path}" + (f" ({language})" if language else "")]
    if span.symbol_type == "doc":
        if span.symbol_name:
            lines.append(f"Section: {span.symbol_name}")
    elif span.symbol_name:
        qualified = f"{span.parent_symbol}.{span.symbol_name}" if span.parent_symbol else span.symbol_name
        lines.append(f"Symbol: {qualified} ({span.symbol_type})")
    elif span.symbol_type == "module":
        lines.append("Symbol: module header")
    if span.signature and not span.text.lstrip().startswith(span.signature.strip()):
        lines.append(f"Signature: {span.signature.splitlines()[0].strip()}")
    if span.symbol_type != "doc":
        used = relevant_imports(imports, span.text)
        if used:
            lines.append("Imports: " + "; ".join(used))
    return "\n".join(lines)[: max_chars_for(HEADER_RESERVE_TOKENS)]


def with_header(header: str, text: str) -> str:
    return f"{header}\n\n{text}"
