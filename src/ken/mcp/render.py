"""Plain-text renderings of tool results: compact, stable, always with exact `path:line` locations."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Any

from ken.search.types import SearchResult


def result_block(number: int, result: SearchResult) -> str:
    head = f"[{number}] {result.location}"
    if result.symbol:
        head += f"  {result.symbol} ({result.symbol_type})"
    elif result.symbol_type:
        head += f"  ({result.symbol_type})"
    body = result.snippet.rstrip("\n")
    if result.truncated:
        body += f"\n… (truncated; open {result.rel_path} at line {result.line_start} for the rest)"
    return f"{head}\n{body}"


def results_text(title: str, results: Sequence[SearchResult], notes: Sequence[str]) -> str:
    parts = [title]
    parts.extend(result_block(n, r) for n, r in enumerate(results, start=1))
    parts.extend(f"note: {note}" for note in notes)
    return "\n\n".join(parts)


def search_title(query: str, count: int, degraded: bool) -> str:
    mode = "keyword only (semantic search unavailable)" if degraded else "semantic + keyword"
    if count == 0:
        return f"No results for {query!r} ({mode})."
    return f"{count} result{'s' if count != 1 else ''} for {query!r} ({mode}):"


def symbol_title(name: str, count: int) -> str:
    if count == 0:
        return f"No definition named {name!r} in the index."
    return f"{count} definition{'s' if count != 1 else ''} matching {name!r}:"


def status_text(data: Mapping[str, Any]) -> str:
    lines = [
        f"ken index at {data['root']}",
        f"  files: {data['files']}, chunks: {data['chunks']}",
        f"  embedder: {data['embedder']} ({data['dim']}d, {data['backend']})"
        + ("" if data["embedder_matches"] else f" - configured is {data['configured_embedder']}, run `ken reindex`"),
        f"  embedded: {data['embedding_pct']:.0f}%",
        f"  last indexed: {_when(data['indexed_at'])}",
        f"  git commit: {data['git_commit'] or '-'} (HEAD {data['git_head'] or '-'})",
        f"  stale files: {data['stale_files']}" + (" - ask the user to run `ken add .`" if data["stale_files"] else ""),
    ]
    return "\n".join(lines)


def _when(timestamp: float | None) -> str:
    if timestamp is None:
        return "never"
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(timestamp))
