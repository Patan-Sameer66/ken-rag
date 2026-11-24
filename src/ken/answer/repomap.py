"""Repo map: compact tree of indexed files + their top-level symbols, capped to a token budget.

Sent with the first question so the LLM knows the project's shape. When the full map is too big it
degrades in steps: fewer symbols per file -> symbols only for source files -> no symbols -> only the
highest-priority files (source, then docs, then tests) with a "… N more files" line.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import PurePosixPath

from ken.answer.context import count_tokens, split_merged
from ken.chunk.types import decode_symbols
from ken.ingest.walker import TEST_DIRS
from ken.store.db import Index

SYMBOL_LEVELS = (12, 4)  # symbols per file at the first two levels
HEADER = "Repository map (indexed files and top-level definitions):"


@dataclass(frozen=True)
class _File:
    rel_path: str
    kind: str
    symbols: tuple[str, ...]  # top-level names, in source order

    @property
    def priority(self) -> int:
        path = PurePosixPath(self.rel_path.lower())
        if any(part in TEST_DIRS for part in path.parts[:-1]) or path.name.startswith("test_"):
            return 2
        return 0 if self.kind == "code" else 1


def build_repo_map(index: Index, budget: int, allowed: Callable[[str], bool] | None = None) -> str:
    """The most detailed map that fits `budget` tokens ("" if not even the header fits).

    `allowed(rel_path)` drops files the current ignore/deny rules would refuse (serve-time guard).
    """
    files = _load(index)
    if allowed is not None:
        files = [f for f in files if allowed(f.rel_path)]
    return render_repo_map(files, budget)


def render_repo_map(files: list[_File], budget: int) -> str:
    levels: list[Callable[[_File], int]] = [
        lambda f: SYMBOL_LEVELS[0],
        lambda f: SYMBOL_LEVELS[1],
        lambda f: SYMBOL_LEVELS[1] if f.priority == 0 else 0,
        lambda f: 0,
    ]
    for symbols_for in levels:
        text = _render(files, symbols_for, hidden=0)
        if count_tokens(text) <= budget:
            return text
    ranked = sorted(files, key=lambda f: (f.priority, f.rel_path))
    low, high, best = 0, len(ranked), ""
    while low <= high:  # most files (by priority) that fit, no symbols
        mid = (low + high) // 2
        text = _render(ranked[:mid], lambda f: 0, hidden=len(ranked) - mid)
        if count_tokens(text) <= budget:
            best, low = text, mid + 1
        else:
            high = mid - 1
    return best


def _render(files: list[_File], symbols_for: Callable[[_File], int], hidden: int) -> str:
    lines = [HEADER]
    current_dir: str | None = None
    for f in sorted(files, key=lambda f: f.rel_path.rpartition("/")[::2]):  # (dir, name): one header per dir
        directory, _, name = f.rel_path.rpartition("/")
        if directory != current_dir:
            lines.append(f"{directory}/" if directory else "./")
            current_dir = directory
        cap = symbols_for(f)
        shown = f.symbols[:cap]
        entry = f"  {name}"
        if shown:
            more = f", +{len(f.symbols) - len(shown)}" if len(f.symbols) > len(shown) else ""
            entry += ": " + ", ".join(shown) + more
        lines.append(entry)
    if hidden:
        lines.append(f"… {hidden} more files")
    return "\n".join(lines)


def _load(index: Index) -> list[_File]:
    entries = index.files()
    tops: dict[str, dict[str, int]] = {path: {} for path in entries}
    if index.count():
        rows = index.table.search().select(["rel_path", "symbols"]).limit(None).to_list()
        for row in rows:
            names = tops.setdefault(row["rel_path"], {})
            for qualified, start, _ in split_merged(decode_symbols(row.get("symbols"))):
                if "." not in qualified:
                    names.setdefault(qualified, start)
    return [
        _File(
            rel_path=path,
            kind=entries[path].kind if path in entries else "code",
            symbols=tuple(sorted(names, key=lambda n: (names[n], n))),
        )
        for path, names in tops.items()
    ]
