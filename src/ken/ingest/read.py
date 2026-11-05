"""Bytes -> normalized text: utf-8 (BOM-aware) first, charset-normalizer fallback; CRLF/CR -> LF."""

from __future__ import annotations

import codecs
import hashlib
import sys
from pathlib import Path

from charset_normalizer import from_bytes

WIN_MAX_PATH = 240  # leave headroom below MAX_PATH (260) for the file name
_LONG_PREFIX = "\\\\?\\"
PREFERRED_LEGACY = frozenset({"cp1252", "latin_1", "iso8859_15"})
LEGACY_CHAOS_SLACK = 0.1
DETECT_SAMPLE_BYTES = 64 * 1024


def decode(data: bytes) -> str | None:
    """Decode file bytes to str (BOM stripped). None when no encoding fits."""
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        try:
            return data.decode("utf-16")
        except UnicodeDecodeError:
            return None
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    return _guess(data)


def _guess(data: bytes) -> str | None:
    """charset-normalizer, biased to Windows-1252/Latin-1 on near-ties (short texts are ambiguous)."""
    results = list(from_bytes(data[:DETECT_SAMPLE_BYTES]))  # sample: detection on 1 MB can take seconds
    if not results:
        return None
    best_chaos = min(m.chaos for m in results)
    chosen = min(results, key=lambda m: m.chaos).encoding
    for match in results:
        candidates = {match.encoding, *match.could_be_from_charset}
        if match.chaos <= best_chaos + LEGACY_CHAOS_SLACK and candidates & PREFERRED_LEGACY:
            chosen = match.encoding
            break
    try:
        return data.decode(chosen, errors="replace")
    except LookupError:
        return None


def normalize(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def os_path(path: Path, platform: str = sys.platform) -> str:
    """Path string usable for I/O; long absolute Windows paths get the `\\\\?\\` prefix."""
    raw = str(path)
    if platform != "win32" or len(raw) < WIN_MAX_PATH or raw.startswith(_LONG_PREFIX):
        return raw
    if raw.startswith("\\\\"):
        return _LONG_PREFIX + "UNC\\" + raw[2:]
    return _LONG_PREFIX + raw.replace("/", "\\")


def read_bytes(path: Path) -> bytes:
    with open(os_path(path), "rb") as fh:
        return fh.read()


def read_text(path: Path) -> str | None:
    """Normalized text of a file, or None when it cannot be decoded."""
    text = decode(read_bytes(path))
    return None if text is None else normalize(text)
