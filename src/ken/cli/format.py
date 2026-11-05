"""Small rendering helpers shared by CLI commands."""

from __future__ import annotations

import time


def ago(timestamp: float | None, now: float | None = None) -> str:
    if timestamp is None:
        return "never"
    delta = max(0.0, (now if now is not None else time.time()) - timestamp)
    for unit, seconds in (("d", 86400), ("h", 3600), ("min", 60)):
        if delta >= seconds:
            return f"{int(delta // seconds)} {unit} ago"
    return "just now"


def plural(count: int, word: str) -> str:
    return f"{count} {word}" if count == 1 else f"{count} {word}s"


def short_sha(sha: str | None) -> str:
    return sha[:7] if sha else "-"
