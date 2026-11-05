"""SourceFile -> Chunks: route by kind, drop secret-bearing spans, add headers, hash and dedupe."""

from __future__ import annotations

import bisect
import dataclasses
import hashlib
from collections.abc import Sequence

from ken.chunk.code import chunk_code
from ken.chunk.context_header import HEADER_RESERVE_TOKENS, build_header, file_imports, with_header
from ken.chunk.identifiers import search_text
from ken.chunk.prose import prose_spans
from ken.chunk.types import Chunk, ChunkedFile, Span, encode_symbols
from ken.config import ChunkSettings, Settings
from ken.ingest.secrets import SecretFinding, scan_secrets
from ken.ingest.types import SourceFile
from ken.models.tokens import chunk_token_cap
from ken.models.types import EmbedderProfile

MIN_BODY_TOKENS = 64
CODE_MARKER = "# %% [code]"


def chunk_file(source: SourceFile, settings: Settings, profile: EmbedderProfile) -> ChunkedFile:
    cap = chunk_token_cap(settings.chunk.max_tokens, profile.max_input_tokens)
    headers = settings.chunk.use_headers
    body_cap = max(MIN_BODY_TOKENS, cap - HEADER_RESERVE_TOKENS) if headers else cap
    spans = _spans(source, body_cap, settings.chunk)
    spans, warnings = _drop_secrets(spans, scan_secrets(source.text), source)
    imports = file_imports(source.text) if source.kind in ("code", "notebook") else ()
    chunks: list[Chunk] = []
    occurrences: dict[str, int] = {}
    for span in spans:
        embed = span.text
        if headers:
            embed = with_header(build_header(source.rel_path, source.language, span, imports), span.text)
        digest = hashlib.sha256(embed.encode("utf-8")).hexdigest()
        occurrence = occurrences.get(digest, 0)
        occurrences[digest] = occurrence + 1
        chunks.append(_chunk(source, span, len(chunks), embed, digest, occurrence))
    return ChunkedFile(tuple(chunks), tuple(warnings), any(c.is_fallback for c in chunks))


def _chunk(source: SourceFile, span: Span, index: int, embed: str, digest: str, occurrence: int) -> Chunk:
    """chunk_id depends on content, not position: inserting a chunk earlier keeps later ids stable."""
    searchable = "\n".join(p for p in (span.text, span.symbol_name, span.parent_symbol, source.rel_path) if p)
    chunk_id = hashlib.sha256(f"{source.rel_path}\x1f{digest}\x1f{occurrence}".encode()).hexdigest()[:32]
    return Chunk(
        chunk_id=chunk_id,
        rel_path=source.rel_path,
        language=source.language,
        chunk_index=index,
        text=span.text,
        embed_text=embed,
        search_text=search_text(searchable),
        chunk_hash=digest,
        line_start=span.line_start,
        line_end=span.line_end,
        page_start=span.page_start,
        page_end=span.page_end,
        cell=span.cell,
        symbol_name=span.symbol_name,
        symbol_type=span.symbol_type,
        parent_symbol=span.parent_symbol,
        is_fallback=span.is_fallback,
        symbols=encode_symbols(span.symbols),
    )


def _spans(source: SourceFile, cap: int, cfg: ChunkSettings) -> list[Span]:
    if source.kind == "code":
        return chunk_code(source.text, source.language, cap, strategy=cfg.strategy)
    if source.kind == "notebook":
        return _notebook_spans(source, cap, cfg)
    spans = prose_spans(source.text, cap, overlap=cfg.prose_overlap)
    return _with_pages(spans, source) if source.kind == "pdf" else spans


def _notebook_spans(source: SourceFile, cap: int, cfg: ChunkSettings) -> list[Span]:
    lines = source.text.split("\n")
    out: list[Span] = []
    for cell_no, start, end in source.cells or ():
        body = "\n".join(lines[start - 1 : end])
        is_code = start >= 2 and lines[start - 2].strip() == CODE_MARKER
        if is_code:
            spans = chunk_code(body, source.language, cap, strategy=cfg.strategy, first_line=start)
        else:
            spans = prose_spans(body, cap, overlap=cfg.prose_overlap, first_line=start)
        out.extend(dataclasses.replace(s, cell=cell_no) for s in spans)
    return out


def _with_pages(spans: list[Span], source: SourceFile) -> list[Span]:
    if not source.pages:
        return spans
    starts = _line_offsets(source.text)
    out = []
    for span in spans:
        low = starts[span.line_start - 1]
        high = starts[min(span.line_end, len(starts) - 1)] if span.line_end < len(starts) else len(source.text)
        pages = [p for p, s, e in source.pages if s < high and e > low]
        if pages:
            span = dataclasses.replace(span, page_start=min(pages), page_end=max(pages))
        out.append(span)
    return out


def _drop_secrets(
    spans: list[Span], findings: Sequence[SecretFinding], source: SourceFile
) -> tuple[list[Span], list[str]]:
    if not findings:
        return spans, []
    newlines = [i for i, ch in enumerate(source.text) if ch == "\n"]
    ranges = [(f.line, bisect.bisect_left(newlines, max(f.start, f.end - 1)) + 1, f.kind) for f in findings]
    kept = [s for s in spans if not any(lo <= s.line_end and hi >= s.line_start for lo, hi, _ in ranges)]
    warnings = [f"{source.rel_path}:{lo}: possible {kind}; chunk not indexed" for lo, _, kind in ranges]
    return kept, warnings


def _line_offsets(text: str) -> list[int]:
    offsets = [0]
    offsets.extend(i + 1 for i, ch in enumerate(text) if ch == "\n")
    return offsets
