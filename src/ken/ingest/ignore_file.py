"""Load .gitignore / .kenignore safely. Ignore files come from the (possibly untrusted) indexed repo.

pathspec compiles patterns to backtracking regexes: many `**` per line or many `*` in one segment
make matching exponential/polynomial (a 14x `a/**/` line took 6 s per path). Such lines are dropped
with a warning; real-world ignore files never need them. Oversized or symlinked ignore files are skipped.
"""

from __future__ import annotations

import codecs
from collections.abc import Iterable
from pathlib import Path

from pathspec import GitIgnoreSpec

from ken.log import get_logger

MAX_IGNORE_FILE_BYTES = 64 * 1024
MAX_IGNORE_LINES = 2000
MAX_LINE_CHARS = 512
MAX_DOUBLE_STARS = 3
MAX_STARS_PER_SEGMENT = 2
MAX_STARS_PER_LINE = 6
MAX_WILDCARD_SEGMENTS = 4  # e.g. "**/" + "*a*/" * 6 + "**" passed the per-segment caps yet took 80 s
_log = get_logger("ingest.ignore")


def load_ignore_file(path: Path) -> GitIgnoreSpec | None:
    """Spec for an ignore file, or None when absent, unreadable, oversized, a symlink or empty."""
    try:
        if path.is_symlink() or not path.is_file():
            return None
        if path.stat().st_size > MAX_IGNORE_FILE_BYTES:
            _log.warning("ignoring %s: larger than %d bytes", path, MAX_IGNORE_FILE_BYTES)
            return None
        data = path.read_bytes()
    except OSError as exc:
        _log.warning("cannot read %s: %s", path, exc)
        return None
    lines = _decode(data).splitlines()
    if len(lines) > MAX_IGNORE_LINES:
        _log.warning("ignoring %s: more than %d lines", path, MAX_IGNORE_LINES)
        return None
    kept = safe_lines(lines, str(path))
    return GitIgnoreSpec.from_lines(kept) if any(line.strip() for line in kept) else None


def safe_lines(lines: Iterable[str], source: str) -> list[str]:
    kept = []
    for line in lines:
        if is_safe_pattern(line):
            kept.append(line)
        else:
            _log.warning("%s: dropped pathological ignore pattern (%d chars)", source, len(line))
    return kept


def is_safe_pattern(line: str) -> bool:
    """Bounds that keep pathspec matching fast: an exhaustive probe of every pattern within these caps
    (wildcard segments drawn from **, *a*, *a, a*, ?*, [a-z]*, *) peaks at ~4 ms on 40-deep paths."""
    if len(line) > MAX_LINE_CHARS or line.count("*") > MAX_STARS_PER_LINE:
        return False
    segments = line.strip().split("/")
    if sum(seg == "**" for seg in segments) > MAX_DOUBLE_STARS:
        return False
    if sum(any(c in seg for c in "*?[") for seg in segments) > MAX_WILDCARD_SEGMENTS:
        return False
    return all(seg == "**" or seg.count("*") <= MAX_STARS_PER_SEGMENT for seg in segments)


def _decode(data: bytes) -> str:
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16", errors="replace")
    return data.decode("utf-8-sig", errors="replace")
