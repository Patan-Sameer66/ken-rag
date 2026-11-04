"""PDF text via pypdf (BSD; PyMuPDF is AGPL). One page range per page, 1-based page numbers."""

from __future__ import annotations

import io
import logging

from pypdf import PdfReader

from ken.errors import ParseError
from ken.ingest.parsers.types import Parsed
from ken.ingest.read import normalize

PAGE_SEPARATOR = "\n\n"
MAX_PAGES = 2000  # resource bounds for hostile PDFs (the byte cap only bounds compressed size)
MAX_TEXT_CHARS = 5_000_000
_SKIP_FIX = "The PDF is skipped (encrypted, scanned or malformed)."


def parse_pdf(rel_path: str, data: bytes) -> Parsed:
    try:
        page_texts = _extract(data)
    except ParseError:
        raise
    except Exception as exc:  # pypdf raises many types on malformed input; all mean "unreadable"
        raise ParseError(f"{rel_path}: cannot read PDF ({type(exc).__name__}: {exc})", _SKIP_FIX) from exc
    parts: list[str] = []
    pages: list[tuple[int, int, int]] = []
    cursor = 0
    for number, page_text in enumerate(page_texts, start=1):
        if parts:
            parts.append(PAGE_SEPARATOR)
            cursor += len(PAGE_SEPARATOR)
        parts.append(page_text)
        pages.append((number, cursor, cursor + len(page_text)))
        cursor += len(page_text)
    if not any(page_texts):
        raise ParseError(f"{rel_path}: PDF has no extractable text", _SKIP_FIX)
    return Parsed(text="".join(parts), kind="pdf", language=None, pages=tuple(pages))


def _extract(data: bytes) -> list[str]:
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    reader = PdfReader(io.BytesIO(data), strict=False)
    if reader.is_encrypted and not reader.decrypt(""):
        raise ParseError("PDF is password-protected", _SKIP_FIX)
    if len(reader.pages) > MAX_PAGES:
        raise ParseError(f"PDF has more than {MAX_PAGES} pages", _SKIP_FIX)
    texts: list[str] = []
    total = 0
    for page in reader.pages:
        texts.append(normalize(page.extract_text() or "").strip())
        total += len(texts[-1])
        if total > MAX_TEXT_CHARS:
            raise ParseError(f"PDF text exceeds {MAX_TEXT_CHARS} characters", _SKIP_FIX)
    return texts
