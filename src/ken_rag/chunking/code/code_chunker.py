"""Code-aware chunker: AST/tree-sitter backends + sub-split + fallback (Task 2.4).

CodeChunker dispatches on file extension to either the Python `ast` backend
or a tree-sitter grammar backend, turns each resulting `SymbolSpan` into one
`Chunk` (or several, if the span is too big for the token budget), and
degrades gracefully to `FallbackChunker` whenever code-aware parsing isn't
possible:
  - unknown/unmapped extension (`language_map.backend_for` returns None)
  - a `.py` file with a syntax error (`python_ast_backend.parse` raises)
  - a tree-sitter grammar that can't be parsed (`treesitter_backend.parse`
    returns None)

Design notes
------------
* Spans are sorted by `line_start` before chunking so output chunk order
  always matches file order, regardless of the order backends emit spans in
  — this matters for citation quality (citations should read top-to-bottom).
* Oversize check: a span's body is compared directly against `PROSE_MAX_TOK`
  (the shared token budget, reused per the plan rather than adding a
  `CODE_MAX_TOK` constant). This is a simpler rule than accounting for header
  cost up front — `subsplit.py` handles the header-cost accounting internally
  for the pieces it produces, so a body that's already within budget doesn't
  need the header-aware check at all.
* An empty list of spans (e.g. a syntactically valid but empty file) returns
  `[]` — a legitimate zero-symbol file is not a parse failure, so it must NOT
  fall back.
* MODULE-kind spans always get `symbol_name=None` (mirrors `ProseChunker`'s
  `None` for unheaded preamble) since there's no real symbol name for
  leftover module-level code.
"""
from __future__ import annotations

from pathlib import Path

from ken_rag.chunking.base import build_chunk, estimate_tokens
from ken_rag.chunking.code import python_ast_backend, treesitter_backend
from ken_rag.chunking.code.language_map import SymbolSpan, backend_for
from ken_rag.chunking.code.subsplit import subsplit_body
from ken_rag.chunking.fallback_chunker import FallbackChunker
from ken_rag.config.defaults import PROSE_MAX_TOK
from ken_rag.domain.enums import ChunkKind
from ken_rag.domain.models import Chunk, ParsedDocument


class CodeChunker:
    """Code-aware chunker satisfying the `Chunker` protocol.

    Splits a `ParsedDocument` of source code into one `Chunk` per symbol
    (function/class/method) plus a `module` chunk for leftover top-level
    code, sub-splitting any symbol whose body exceeds the token budget.
    Falls back to `FallbackChunker` whenever code-aware parsing fails or the
    extension isn't recognized.
    """

    def __init__(self, max_tokens: int = PROSE_MAX_TOK) -> None:
        self._max_tokens = max_tokens
        self._fallback = FallbackChunker(max_tokens=max_tokens)

    def chunk(
        self,
        doc: ParsedDocument,
        file_path: str,
        content_hash: str,
    ) -> list[Chunk]:
        """Split *doc* into code-aware chunks, falling back when necessary."""
        ext = Path(file_path).suffix
        backend = backend_for(ext)
        if backend is None:
            return self._fallback.chunk(doc, file_path, content_hash)

        backend_name, grammar = backend

        if backend_name == "ast":
            try:
                spans = python_ast_backend.parse(doc.text)
            except SyntaxError:
                return self._fallback.chunk(doc, file_path, content_hash)
        else:
            parsed = treesitter_backend.parse(doc.text, grammar)
            if parsed is None:
                return self._fallback.chunk(doc, file_path, content_hash)
            spans = parsed

        if not spans:
            return []

        return self._build_chunks(spans, doc, file_path, content_hash)

    def _build_chunks(
        self,
        spans: list[SymbolSpan],
        doc: ParsedDocument,
        file_path: str,
        content_hash: str,
    ) -> list[Chunk]:
        """Turn *spans* (sorted by line_start) into an ordered list of Chunks."""
        source_lines = doc.text.splitlines()
        ordered_spans = sorted(spans, key=lambda s: s.line_start)

        chunks: list[Chunk] = []
        chunk_index = 0

        for span in ordered_spans:
            body_lines = source_lines[span.line_start - 1 : span.line_end]
            body_text = "\n".join(body_lines)
            symbol_name = span.name if span.kind != ChunkKind.MODULE.value else None
            chunk_kind = ChunkKind(span.kind)

            if estimate_tokens(body_text) <= self._max_tokens:
                chunks.append(
                    build_chunk(
                        text=body_text,
                        file_path=file_path,
                        file_type=doc.file_type,
                        content_hash=content_hash,
                        chunk_index=chunk_index,
                        line_start=span.line_start,
                        line_end=span.line_end,
                        symbol_name=symbol_name,
                        chunk_kind=chunk_kind,
                    )
                )
                chunk_index += 1
                continue

            pieces = subsplit_body(
                span.header_text,
                body_lines,
                line_start=span.line_start,
                max_tokens=self._max_tokens,
            )
            for piece_text, piece_start, piece_end in pieces:
                chunks.append(
                    build_chunk(
                        text=piece_text,
                        file_path=file_path,
                        file_type=doc.file_type,
                        content_hash=content_hash,
                        chunk_index=chunk_index,
                        line_start=piece_start,
                        line_end=piece_end,
                        symbol_name=symbol_name,
                        chunk_kind=chunk_kind,
                    )
                )
                chunk_index += 1

        return chunks
