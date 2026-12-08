"""Hybrid retrieval: vector + full-text, fused with weighted RRF, symbol boosts, filters and dedupe."""

from __future__ import annotations

import dataclasses
import fnmatch
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from ken.chunk.types import decode_symbols
from ken.config import SearchSettings
from ken.errors import KenError
from ken.log import get_logger, log_query
from ken.models.embedder import Embedder
from ken.search.query import QueryPlan, plan_query
from ken.search.rerank import RERANK_TOP, Reranker, get_reranker, rerank_order
from ken.search.types import Explain, SearchFilters, SearchResponse, SearchResult
from ken.store.db import Index, sql_string

DEFAULT_CANDIDATES = 40
DEFAULT_RRF_K = 60
SYMBOL_BOOST = 2.0  # x 1/(rrf_k + 1): an exact symbol hit counts like rank 1 on both lists
PARTIAL_SYMBOL_BOOST = 0.5
# Query names a class that was split into method chunks: the constructor stands in for the class
# (below a whole-class chunk), other methods get a smaller lift. Java/C++ ctors are `Foo.Foo` = exact.
CONSTRUCTOR_BOOST = 1.5
MEMBER_BOOST = 0.5
CONSTRUCTOR_NAMES = frozenset({"__init__", "constructor", "new", "initialize", "__construct"})
PATH_FILTER_OVERSAMPLE = 4
DEDUPE_OVERLAP = 0.5
RESULT_COLUMNS = [
    "chunk_id", "rel_path", "language", "text", "line_start", "line_end", "page_start", "page_end", "cell",
    "symbol_name", "symbol_type", "parent_symbol", "symbols",
]  # fmt: skip

_log = get_logger("search")


@dataclass
class _Candidate:
    row: dict[str, Any]
    vector_rank: int | None = None
    fts_rank: int | None = None
    score: float = 0.0
    boosts: list[str] = field(default_factory=list)


def search(
    index: Index,
    embedder: Embedder | None,
    query: str,
    k: int = 5,
    filters: SearchFilters | None = None,
    explain: bool = False,
    rerank: bool | None = None,
    *,
    config: SearchSettings | None = None,
    snippet_lines: int = 40,
    snippet_chars: int = 1500,
    mode: str = "hybrid",
    reranker: Reranker | None = None,
) -> SearchResponse:
    """Top-k chunks for `query`. Works keyword-only (degraded) when the embedder is unavailable.

    `mode` = "vector" | "fts" restricts retrieval to one side (used by the eval harness).
    `rerank` (default: `config.rerank`) reorders the top candidates with a cross-encoder; `reranker`
    injects one (tests, eval), otherwise the configured fastembed model is loaded offline.
    """
    log_query(_log, query)
    filters = filters or SearchFilters()
    candidates = config.candidates if config else DEFAULT_CANDIDATES
    rrf_k = config.rrf_k if config else DEFAULT_RRF_K
    if filters.path_glob:
        candidates *= PATH_FILTER_OVERSAMPLE
    plan = plan_query(query)
    where = where_clause(filters)
    notes: list[str] = []
    vector_rows, degraded = (
        ([], False) if mode == "fts" else _vector_side(index, embedder, query, where, candidates, notes)
    )
    fts_rows = [] if mode == "vector" else _fts_side(index, plan, where, candidates, notes)
    fused = _fuse(vector_rows, fts_rows, plan, rrf_k)
    ranked = [c for c in fused if _path_ok(c.row["rel_path"], filters.path_glob)]
    ranked = _dedupe(sorted(ranked, key=lambda c: c.score, reverse=True))
    reranked = False
    if rerank if rerank is not None else bool(config and config.rerank):
        ranked, reranked = _rerank(query, ranked, reranker or _configured_reranker(config), notes)
    ranked = ranked[: max(1, k)]
    if not index.meta.embedding_complete:
        notes.append("Some chunks are not embedded yet (run `ken add .`); they are found by keyword only.")
    results = tuple(_result(c, explain, snippet_lines, snippet_chars) for c in ranked)
    return SearchResponse(query=query, results=results, degraded=degraded, notes=tuple(notes), reranked=reranked)


def _configured_reranker(config: SearchSettings | None) -> Reranker | None:
    return get_reranker(config.rerank_model) if config and config.rerank_model else None


def _rerank(
    query: str, ranked: list[_Candidate], reranker: Reranker | None, notes: list[str]
) -> tuple[list[_Candidate], bool]:
    """Cross-encoder order for the top RERANK_TOP candidates; the rest keep their fused order.

    Head scores become 1 + sigmoid(logit) so they always sit above the tail's RRF scores (< 1).
    Returns (candidates, applied).
    """
    head, tail = ranked[:RERANK_TOP], ranked[RERANK_TOP:]
    if reranker is None:
        notes.append("Reranking is on but no rerank model is configured ([search].rerank_model).")
        return ranked, False
    if not head:
        return ranked, True
    documents = [c.row["rel_path"] + "\n" + c.row["text"] for c in head]
    try:
        order = rerank_order(query, documents, reranker)
    except KenError as exc:
        notes.append(f"Reranking unavailable ({exc.message}); showing fused order.")
        return ranked, False
    reordered = [
        dataclasses.replace(head[i], score=1.0 + _sigmoid(logit), boosts=[*head[i].boosts, f"rerank {logit:.3f}"])
        for i, logit in order
    ]
    return reordered + tail, True


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, x))))


def where_clause(filters: SearchFilters) -> str | None:
    parts = []
    if filters.lang:
        parts.append(f"language = {sql_string(filters.lang.lower())}")
    if filters.symbol_type:
        parts.append(f"symbol_type = {sql_string(filters.symbol_type.lower())}")
    return " AND ".join(parts) or None


def _vector_side(
    index: Index, embedder: Embedder | None, query: str, where: str | None, n: int, notes: list[str]
) -> tuple[list[dict[str, Any]], bool]:
    if embedder is None:
        notes.append("Semantic search unavailable; showing keyword matches only.")
        return [], True
    try:
        vector = embedder.embed_query(query)
    except KenError as exc:
        notes.append(f"Semantic search unavailable ({exc.message}); showing keyword matches only.")
        return [], True
    clause = "vector IS NOT NULL" + (f" AND {where}" if where else "")
    builder = index.table.search(vector).distance_type("cosine").where(clause, prefilter=True)
    try:  # explicit score column: lance warns on every query when it is auto-projected
        return builder.select([*RESULT_COLUMNS, "_distance"]).limit(n).to_list(), False
    except (RuntimeError, ValueError, OSError) as exc:  # e.g. query dim != index dim mid-switch
        _log.warning("vector search failed: %s", exc)
        notes.append("Semantic search failed on this index; showing keyword matches only.")
        return [], True


def _fts_side(index: Index, plan: QueryPlan, where: str | None, n: int, notes: list[str]) -> list[dict[str, Any]]:
    if not plan.fts_text:
        return []
    try:
        builder = index.table.search(plan.fts_text, query_type="fts")
        if where:
            builder = builder.where(where, prefilter=True)
        return builder.select([*RESULT_COLUMNS, "_score"]).limit(n).to_list()
    except (RuntimeError, ValueError, OSError) as exc:  # e.g. FTS index not built yet
        _log.debug("fts search failed: %s", exc)
        notes.append("Keyword index unavailable; run `ken add .`.")
        return []


def _fuse(vector_rows: Sequence[dict], fts_rows: Sequence[dict], plan: QueryPlan, rrf_k: int) -> list[_Candidate]:
    by_id: dict[str, _Candidate] = {}
    for rank, row in enumerate(vector_rows, start=1):
        cand = by_id.setdefault(row["chunk_id"], _Candidate(row))
        cand.vector_rank = rank
        cand.score += plan.vector_weight / (rrf_k + rank)
    for rank, row in enumerate(fts_rows, start=1):
        cand = by_id.setdefault(row["chunk_id"], _Candidate(row))
        cand.fts_rank = rank
        cand.score += plan.fts_weight / (rrf_k + rank)
    unit = 1.0 / (rrf_k + 1)
    for cand in by_id.values():
        _apply_symbol_boost(cand, plan, unit)
    return list(by_id.values())


def _apply_symbol_boost(cand: _Candidate, plan: QueryPlan, unit: float) -> None:
    contained = {name for name, _, _ in decode_symbols(cand.row.get("symbols"))}
    if not contained:
        return
    names = contained | {q.rpartition(".")[2] for q in contained}  # "Store.get" also answers to "get"
    wanted = set(plan.identifiers) | ({plan.text.strip()} if " " not in plan.text.strip() else set())
    hit = sorted(wanted & names)
    owners = {q.rpartition(".")[0]: q.rpartition(".")[2] for q in contained if "." in q}
    member_of = sorted(wanted & owners.keys())
    if hit:
        cand.score += SYMBOL_BOOST * unit
        cand.boosts.append(f"exact symbol {hit[0]}")
    elif member_of:  # a big class is chunked per method: its name must still find them
        owner = member_of[0]
        is_ctor = owners[owner] in CONSTRUCTOR_NAMES
        cand.score += (CONSTRUCTOR_BOOST if is_ctor else MEMBER_BOOST) * unit
        cand.boosts.append(f"{'constructor' if is_ctor else 'member'} of {owner}")
    elif {w.lower() for w in wanted} & {n.lower() for n in names}:
        cand.score += PARTIAL_SYMBOL_BOOST * unit
        cand.boosts.append("symbol (case-insensitive)")


def _path_ok(rel_path: str, glob: str | None) -> bool:
    if not glob:
        return True
    if not any(ch in glob for ch in "*?["):  # plain folder/file prefix: "src/auth"
        return rel_path == glob or rel_path.startswith(glob.rstrip("/") + "/")
    return fnmatch.fnmatchcase(rel_path, glob) or fnmatch.fnmatchcase(rel_path, glob.replace("**/", ""))


def _dedupe(ranked: list[_Candidate]) -> list[_Candidate]:
    """Drop chunks that mostly overlap a better-ranked chunk of the same file (prose overlap, windows)."""
    kept: list[_Candidate] = []
    for cand in ranked:
        row = cand.row
        if not any(_overlap(row, k.row) > DEDUPE_OVERLAP for k in kept if k.row["rel_path"] == row["rel_path"]):
            kept.append(cand)
    return kept


def _overlap(a: dict, b: dict) -> float:
    shared = min(a["line_end"], b["line_end"]) - max(a["line_start"], b["line_start"]) + 1
    shortest = min(a["line_end"] - a["line_start"], b["line_end"] - b["line_start"]) + 1
    return max(0, shared) / max(1, shortest)


def _result(cand: _Candidate, explain: bool, max_lines: int, max_chars: int) -> SearchResult:
    row = cand.row
    snippet, truncated = trim_snippet(row["text"], max_lines, max_chars)
    return SearchResult(
        rel_path=row["rel_path"],
        line_start=row["line_start"],
        line_end=row["line_end"],
        page=row.get("page_start"),
        page_end=row.get("page_end"),
        cell=row.get("cell"),
        symbol_name=row.get("symbol_name"),
        symbol_type=row.get("symbol_type"),
        parent_symbol=row.get("parent_symbol"),
        language=row.get("language"),
        score=round(cand.score, 6),
        snippet=snippet,
        truncated=truncated,
        explain=Explain(cand.vector_rank, cand.fts_rank, round(cand.score, 6), tuple(cand.boosts)) if explain else None,
    )


def trim_snippet(text: str, max_lines: int, max_chars: int) -> tuple[str, bool]:
    lines = text.split("\n")
    clipped = "\n".join(lines[:max_lines])
    truncated = len(lines) > max_lines
    if len(clipped) > max_chars:
        clipped, truncated = clipped[:max_chars].rstrip(), True
    return clipped, truncated
