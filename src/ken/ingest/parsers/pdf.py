"""PDF text via pypdf (BSD; PyMuPDF is AGPL). One page range per page, 1-based page numbers.

pypdf runs in a spawned child process (`isolated.IsolatedRunner`) with a hard wall-clock timeout: a
crafted small PDF can make pypdf loop or eat CPU/RAM, and only a separate process can be stopped
reliably. A timeout or crash becomes a ParseError, so the walker reports a skip. Limits travel as
arguments because the child re-imports this module (monkeypatched values would not reach it).
"""

from __future__ import annotations

import io
import logging
from collections.abc import Callable
from typing import Any

from ken.errors import ParseError
from ken.ingest.parsers.isolated import IsolatedRunner, WorkerDied, WorkerTimeout
from ken.ingest.parsers.types import Parsed
from ken.ingest.read import normalize

PAGE_SEPARATOR = "\n\n"
MAX_PAGES = 2000  # resource bounds for hostile PDFs (the byte cap only bounds compressed size)
MAX_TEXT_CHARS = 5_000_000
PARSE_TIMEOUT_S = 20.0  # wall clock for one PDF (incl. child start-up on the first PDF)
_SKIP_FIX = "The PDF is skipped (encrypted, scanned or malformed)."
_RUNNER = IsolatedRunner()

# (data, max_pages, max_chars) -> page texts. Must be a module-level function (pickled by reference
# into the child); tests swap it for a slow/crashing stand-in.
Extractor = Callable[[bytes, int, int], list[str]]


class _TextCapReached(Exception):
    pass


def parse_pdf(rel_path: str, data: bytes) -> Parsed:
    page_texts = _extract_isolated(rel_path, data)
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


def _extract_isolated(rel_path: str, data: bytes) -> list[str]:
    """Run `_EXTRACTOR` in the parser child; it is killed after PARSE_TIMEOUT_S. All failures -> ParseError."""
    try:
        status, payload = _RUNNER.run(_EXTRACTOR, (data, MAX_PAGES, MAX_TEXT_CHARS), PARSE_TIMEOUT_S)
    except WorkerTimeout:
        raise ParseError(f"{rel_path}: PDF took too long to parse", _SKIP_FIX) from None
    except WorkerDied as exc:  # crashed, out of memory, killed from outside
        raise ParseError(f"{rel_path}: PDF parser stopped unexpectedly ({exc})", _SKIP_FIX) from None
    if status == "ok":
        return list(payload)
    detail = payload if status == "ken_error" else f"cannot read PDF ({payload})"
    raise ParseError(f"{rel_path}: {detail}", _SKIP_FIX)


def extract_pages(data: bytes, max_pages: int, max_chars: int) -> list[str]:
    """Page texts (normalized). Stops as soon as `max_chars` is exceeded, even in the middle of a page."""
    from pypdf import PdfReader  # imported in the child only

    logging.getLogger("pypdf").setLevel(logging.ERROR)
    reader = PdfReader(io.BytesIO(data), strict=False)
    if reader.is_encrypted and not reader.decrypt(""):
        raise ParseError("PDF is password-protected", _SKIP_FIX)
    if len(reader.pages) > max_pages:
        raise ParseError(f"PDF has more than {max_pages} pages", _SKIP_FIX)
    texts: list[str] = []
    total = 0
    for page in reader.pages:
        texts.append(normalize(_page_text(page, max_chars - total, max_chars)).strip())
        total += len(texts[-1])
        if total > max_chars:
            raise ParseError(f"PDF text exceeds {max_chars} characters", _SKIP_FIX)
    return texts


def _page_text(page: Any, budget: int, max_chars: int) -> str:
    seen = 0

    def count(text: str, *_: object) -> None:
        nonlocal seen
        seen += len(text)
        if seen > budget:
            raise _TextCapReached

    try:
        return page.extract_text(visitor_text=count) or ""
    except _TextCapReached:
        raise ParseError(f"PDF text exceeds {max_chars} characters", _SKIP_FIX) from None


_EXTRACTOR: Extractor = extract_pages
