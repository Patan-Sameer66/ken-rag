"""Contextual chunk headers: file, symbol, signature and relevant imports prepended to embedded text only."""

from __future__ import annotations

import re

from ken.chunk.identifiers import IDENTIFIER
from ken.chunk.types import Span
from ken.models.tokens import max_chars_for

HEADER_RESERVE_TOKENS = 80  # chunkers get cap - reserve when headers are on
MAX_IMPORT_LINES = 5
IMPORT_SCAN_LINES = 200
_IMPORT = re.compile(
    r"^\s*(?:"
    r"import\s+[\w.{*\"'@/]"  # python / java / js / ts / go single
    r"|from\s+[\w.]+\s+import\s"  # python
    r"|use\s+[\w:\\{}, *]+;"  # rust / php
    r"|using\s+[\w.]+;"  # c#
    r"|#include\s*[<\"]"  # c / c++
    r"|(?:const|let|var)\s+.+=\s*require\("  # node
    r")"
)
_GO_IMPORT_BLOCK = re.compile(r"^\s*import\s*\(\s*$")
_KEYWORDS = frozenset({"import", "from", "use", "using", "require", "include", "as", "const", "let", "var"})


def file_imports(text: str) -> tuple[str, ...]:
    """Import lines near the top of a file (language-agnostic, cheap). Go import blocks are flattened."""
    found: list[str] = []
    in_go_block = False
    for line in text.split("\n", IMPORT_SCAN_LINES)[:IMPORT_SCAN_LINES]:
        stripped = line.strip()
        if in_go_block:
            if stripped.startswith(")"):
                in_go_block = False
            elif stripped and not stripped.startswith("//"):
                found.append(f"import {stripped}")
        elif _GO_IMPORT_BLOCK.match(line):
            in_go_block = True
        elif _IMPORT.match(line):
            found.append(stripped)
    return tuple(found)


def relevant_imports(imports: tuple[str, ...], chunk_text: str) -> list[str]:
    """Imports whose bound names (first or last path segment) appear in the chunk."""
    used = set()
    for match in IDENTIFIER.finditer(chunk_text):
        segments = re.split(r"[.:]+", match.group(0))
        used.update((segments[0], segments[-1]))
    picked: list[str] = []
    for line in imports:
        names: set[str] = set()
        for match in IDENTIFIER.finditer(line):
            segments = re.split(r"[.:]+", match.group(0))
            names.update((segments[0], segments[-1]))
        if (names - _KEYWORDS) & used:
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
