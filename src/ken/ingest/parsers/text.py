"""Plain text, markdown and source code: decode + normalize, nothing else."""

from __future__ import annotations

from ken.errors import ParseError
from ken.ingest.parsers.types import Parsed
from ken.ingest.read import decode, normalize
from ken.ingest.types import Kind


def decode_text(rel_path: str, data: bytes) -> str:
    text = decode(data)
    if text is None:
        raise ParseError(f"{rel_path}: cannot detect text encoding", "The file is skipped.")
    return normalize(text)


def parse_text(rel_path: str, data: bytes, kind: Kind, language: str | None) -> Parsed:
    return Parsed(text=decode_text(rel_path, data), kind=kind, language=language)
