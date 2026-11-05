"""Exact / prefix symbol lookup. No embedding call, so it works when Ollama is down.

Uses each chunk's `symbols` column, so a method inside a whole-class chunk is still found and cited
with its own line range.
"""

from __future__ import annotations

from ken.chunk.types import decode_symbols
from ken.search.hybrid import RESULT_COLUMNS, trim_snippet
from ken.search.types import SearchResult
from ken.store.db import Index, sql_string

MAX_SCAN = 500


def find_symbol(
    index: Index,
    name: str,
    symbol_type: str | None = None,
    *,
    limit: int = 20,
    snippet_lines: int = 40,
    snippet_chars: int = 1500,
) -> list[SearchResult]:
    """Definitions named `name` (or `Parent.name`), best first: exact > case-insensitive > prefix."""
    wanted = name.strip()
    leaf = wanted.rpartition(".")[2]
    if not leaf:
        return []
    clauses = [f"lower(symbols) LIKE {sql_string('%' + _escape_like(leaf.lower()) + '%')}"]
    if symbol_type:
        clauses.append(f"symbol_type = {sql_string(symbol_type.lower())}")
    rows = index.table.search().where(" AND ".join(clauses)).select(RESULT_COLUMNS).limit(MAX_SCAN).to_list()
    matches: dict[tuple[str, str, int], tuple[int, SearchResult]] = {}
    for row in rows:
        for qualified, start, end in decode_symbols(row.get("symbols")):
            score = _match_score(qualified, wanted)
            if score:
                key = (row["rel_path"], qualified, start)
                result = _to_result(row, qualified, start, end, score, snippet_lines, snippet_chars)
                if key not in matches or matches[key][0] < score:
                    matches[key] = (score, result)
    ranked = sorted(matches.values(), key=lambda item: (-item[0], item[1].rel_path, item[1].line_start))
    return [result for _, result in ranked[:limit]]


def _match_score(qualified: str, wanted: str) -> int:
    """3 exact, 2 case-insensitive, 1 prefix; `Parent.name` queries must match the qualified tail."""
    if "." in wanted:
        target, query = qualified, wanted
        if not (target == query or target.endswith("." + query)):
            return 2 if target.lower().endswith(query.lower()) else 0
        return 3
    leaf = qualified.rpartition(".")[2]
    if leaf == wanted:
        return 3
    if leaf.lower() == wanted.lower():
        return 2
    return 1 if leaf.lower().startswith(wanted.lower()) else 0


def _to_result(
    row: dict, qualified: str, start: int, end: int, score: int, max_lines: int, max_chars: int
) -> SearchResult:
    lines = row["text"].split("\n")
    offset = start - row["line_start"]
    body = "\n".join(lines[offset : offset + (end - start) + 1]) if 0 <= offset < len(lines) else row["text"]
    snippet, truncated = trim_snippet(body, max_lines, max_chars)
    parent, _, leaf = qualified.rpartition(".")
    own = leaf == (row.get("symbol_name") or "")
    return SearchResult(
        rel_path=row["rel_path"],
        line_start=start,
        line_end=end,
        page=row.get("page_start"),
        page_end=row.get("page_end"),
        cell=row.get("cell"),
        symbol_name=leaf,
        symbol_type=row.get("symbol_type") if own else ("method" if parent else "function"),
        parent_symbol=parent or None,
        language=row.get("language"),
        score=float(score),
        snippet=snippet,
        truncated=truncated,
    )


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
