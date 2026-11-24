"""Tool logic behind `ken mcp`, independent of the MCP SDK (unit-testable with fakes).

One `KenService` per server process; the SDK runs sync tools in worker threads. Two locks:
- `_lock` (short): service state and every read of the shared reader `Index` (incl. its `ken reindex` swap).
- `_refresh_lock`: held by the one call that is re-indexing changed files (Ollama embedding, PDF parsing),
  outside `_lock`. Other calls never wait for it: they answer from the current index with an
  "index updating" note. The refresh writes through its own `Index` (see `freshness.refresh`).
The index is opened lazily and re-resolved on every call, so a server started before
`ken add .` starts working as soon as the index exists, and follows `ken reindex` switches.
"""

from __future__ import annotations

import dataclasses
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ken.config import Settings, load_settings
from ken.errors import KenError, NoIndex
from ken.ingest.git import repo_info
from ken.log import get_logger
from ken.mcp import render
from ken.mcp.freshness import RefreshOutcome, detect_stale, refresh
from ken.mcp.guard import ServeGuard
from ken.models.embedder import Embedder, create_embedder
from ken.paths import find_project_root
from ken.search.hybrid import search as hybrid_search
from ken.search.symbols import find_symbol
from ken.search.types import SearchFilters, SearchResponse
from ken.store.db import Index, expected_profile_hash

MAX_K = 20
MAX_SYMBOLS = 20
MAX_QUERY_CHARS = 2000
MAX_FILTER_CHARS = 200  # lang / path_glob: fnmatch compiles a regex per call
MAX_FILTER_WILDCARDS = 8
STALE_CHECK_INTERVAL_S = 2.0  # at most one disk scan per this many seconds (agents call in bursts)
SEARCH_TYPES = ("function", "method", "class", "module", "doc")
NO_INDEX_FIX = "Ask the user to run `ken add .` in the project folder, then retry."

EmbedderFactory = Callable[[Settings], Embedder]
SettingsLoader = Callable[[Path], Settings]
_log = get_logger("mcp")


@dataclass(frozen=True)
class ToolOutput:
    text: str
    data: dict[str, Any]


class KenService:
    def __init__(
        self,
        start: Path,
        *,
        auto_refresh: bool | None = None,
        embedder_factory: EmbedderFactory = create_embedder,
        settings_loader: SettingsLoader = load_settings,
        check_interval_s: float = STALE_CHECK_INTERVAL_S,
    ) -> None:
        self.start = Path(start).resolve()
        self._auto_refresh = auto_refresh
        self._embedder_factory = embedder_factory
        self._settings_loader = settings_loader
        self._check_interval_s = check_interval_s
        self._lock = threading.Lock()
        self._refresh_lock = threading.Lock()
        self._index: Index | None = None
        self._settings: Settings | None = None
        self._embedder: Embedder | None = None
        self._embedder_error: str | None = None
        self._guard: ServeGuard | None = None
        self._last_check = float("-inf")
        self._last_outcome = RefreshOutcome(stale=0)

    # -- tools --------------------------------------------------------------------------------

    def search(
        self,
        query: str,
        k: int = 5,
        lang: str | None = None,
        path_glob: str | None = None,
        symbol_type: str | None = None,
    ) -> ToolOutput:
        query = _clean_query(query)
        filters = SearchFilters(lang=_opt(lang), path_glob=_opt(path_glob), symbol_type=_symbol_type(symbol_type))
        notes: list[str] = []
        with self._lock:
            index, settings = self._open()
            embedder = self._search_embedder(index, settings, notes)
        outcome = self._freshen(index, settings, embedder, allow_write=True)
        query_embedder = _embed_outside_lock(embedder, query)  # slow on a cold model: never under `_lock`
        with self._lock:
            index, settings = self._open()  # follow a switch that happened meanwhile
            if not self._embedder_matches(index, settings):
                query_embedder = None  # switched to another embedder meanwhile: keyword results only
            response = hybrid_search(
                index,
                query_embedder,
                query,
                k=max(1, min(MAX_K, int(k))),
                filters=filters,
                config=settings.search,
                snippet_lines=settings.mcp.snippet_max_lines,
                snippet_chars=settings.mcp.snippet_max_chars,
            )
            kept, withheld = self._guard_now(index, settings).filter(response.results)
        notes.extend(response.notes)
        notes.extend(_freshness_notes(outcome, withheld))
        final = dataclasses.replace(response, results=kept, stale_files=outcome.stale, notes=tuple(notes))
        title = render.search_title(query, len(kept), final.degraded)
        return ToolOutput(render.results_text(title, kept, final.notes), _search_data(final, outcome))

    def find_symbol(self, name: str, symbol_type: str | None = None) -> ToolOutput:
        wanted = (name or "").strip()
        if not wanted or len(wanted) > MAX_QUERY_CHARS:
            raise KenError("Symbol name is empty or too long.", "Pass a function, method or class name.")
        kind = _symbol_type(symbol_type)
        with self._lock:
            index, settings = self._open()
        outcome = self._freshen(index, settings, None, allow_write=False)
        with self._lock:
            index, settings = self._open()
            found = find_symbol(
                index,
                wanted,
                kind,
                limit=MAX_SYMBOLS,
                snippet_lines=settings.mcp.snippet_max_lines,
                snippet_chars=settings.mcp.snippet_max_chars,
            )
            kept, withheld = self._guard_now(index, settings).filter(found)
        notes = _freshness_notes(outcome, withheld)
        response = SearchResponse(query=wanted, results=kept, stale_files=outcome.stale, notes=tuple(notes))
        text = render.results_text(render.symbol_title(wanted, len(kept)), kept, notes)
        return ToolOutput(text, _search_data(response, outcome))

    def status(self) -> ToolOutput:
        with self._lock:
            index, settings = self._open()
            total = index.count()
            embedded = index.count("vector IS NOT NULL") if total else 0
            meta = index.meta
            data: dict[str, Any] = {
                "root": str(index.root),
                "files": len(index.files()),
                "chunks": total,
                "embedder": meta.embedder,
                "dim": meta.dim,
                "backend": meta.backend,
                "configured_embedder": settings.embed.model,
                "embedder_matches": self._embedder_matches(index, settings),
                "embedding_pct": round(100.0 * embedded / total, 1) if total else 100.0,
                "indexed_at": meta.indexed_at,
                "git_commit": meta.git_commit,
                "schema_version": meta.schema_version,
                "ken_version": meta.ken_version,
            }
        data["git_head"] = repo_info(index.root).head  # git subprocess + tree scan: outside `_lock`
        data["stale_files"] = detect_stale(index, settings).count
        return ToolOutput(render.status_text(data), data)

    def close(self) -> None:
        with self._lock:
            self._drop_embedder()

    # -- internals ----------------------------------------------------------------------------

    def _open(self) -> tuple[Index, Settings]:
        if self._index is not None and self._settings is not None:
            try:
                if self._index.reopen_if_switched():  # `ken reindex` / `ken model embedder` ran meanwhile
                    self._guard = None
                    self._settings = self._settings_loader(self._index.root)
                    self._drop_embedder()
                return self._index, self._settings
            except NoIndex:
                self._reset()
                raise NoIndex(f"The ken index at {self.start} was removed.", NO_INDEX_FIX) from None
        root = find_project_root(self.start)
        if root is None:
            raise NoIndex(f"No ken index for {self.start} or any parent folder.", NO_INDEX_FIX)
        settings = self._settings_loader(root)
        self._index = Index.open(root, settings, check_embedder=False)
        self._settings = settings
        return self._index, settings

    def _drop_embedder(self) -> None:
        if self._embedder is not None:
            getattr(self._embedder, "close", lambda: None)()
        self._embedder = None
        self._embedder_error = None

    def _reset(self) -> None:
        self._index = self._settings = self._guard = None
        self._last_check = float("-inf")
        self._last_outcome = RefreshOutcome(stale=0)

    @staticmethod
    def _embedder_matches(index: Index, settings: Settings) -> bool:
        return index.meta.profile_hash == expected_profile_hash(settings, index.meta.backend)

    def _search_embedder(self, index: Index, settings: Settings, notes: list[str]) -> Embedder | None:
        if not self._embedder_matches(index, settings):
            notes.append(
                f"Index was built with embedder '{index.meta.embedder}' but '{settings.embed.model}' is configured; "
                "keyword results only. Ask the user to run `ken reindex`."
            )
            return None
        if self._embedder is None and self._embedder_error is None:
            try:
                self._embedder = self._embedder_factory(settings)
            except KenError as exc:
                self._embedder_error = exc.message
        if self._embedder is None:
            notes.append(f"Semantic search unavailable ({self._embedder_error}); keyword results only.")
        return self._embedder

    def _auto_refresh_on(self, settings: Settings) -> bool:
        return settings.mcp.auto_refresh if self._auto_refresh is None else self._auto_refresh

    def _freshen(
        self, index: Index, settings: Settings, embedder: Embedder | None, *, allow_write: bool
    ) -> RefreshOutcome:
        """Stale check + small re-index, at most one at a time; callers must NOT hold `_lock`."""
        recent = self._recent_outcome()
        if recent is not None:
            return recent
        if not self._refresh_lock.acquire(blocking=False):  # another tool call is refreshing: don't wait
            with self._lock:
                return RefreshOutcome(stale=self._last_outcome.stale, updating=True)
        try:
            recent = self._recent_outcome()  # a refresh may have finished between the check and the acquire
            if recent is not None:
                return recent
            outcome = self._refresh(index, settings, embedder, allow_write=allow_write)
            with self._lock:
                self._last_check = time.monotonic()
                self._last_outcome = outcome
                self._guard = None  # ignore files may have changed too
            return outcome
        finally:
            self._refresh_lock.release()

    def _recent_outcome(self) -> RefreshOutcome | None:
        with self._lock:
            if time.monotonic() - self._last_check < self._check_interval_s:
                return dataclasses.replace(self._last_outcome, refreshed=0, error=None)
            return None

    def _refresh(
        self, index: Index, settings: Settings, embedder: Embedder | None, *, allow_write: bool
    ) -> RefreshOutcome:
        writer = embedder if allow_write and self._auto_refresh_on(settings) else None  # None = report only
        try:
            return refresh(index, settings, writer, settings.mcp.auto_refresh_max_files)
        except (OSError, ValueError, RuntimeError, KenError) as exc:  # a failed check never fails the search
            _log.warning("stale check failed: %s", exc)
            with self._lock:
                stale = self._last_outcome.stale
            return RefreshOutcome(stale=stale, error="could not check for changed files.")

    def _guard_now(self, index: Index, settings: Settings) -> ServeGuard:
        if self._guard is None:
            self._guard = ServeGuard.for_root(index.root, settings)
        return self._guard


class _PrecomputedQuery:
    """Embedder view whose query vector (or failure) was computed before taking the service lock."""

    def __init__(self, inner: Embedder, vector: list[float] | None, error: KenError | None) -> None:
        self.profile = inner.profile
        self._inner, self._vector, self._error = inner, vector, error

    def dim(self) -> int:
        return self._inner.dim()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._inner.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        if self._error is not None:
            raise self._error
        assert self._vector is not None
        return self._vector


def _embed_outside_lock(embedder: Embedder | None, query: str) -> Embedder | None:
    if embedder is None:
        return None
    try:
        return _PrecomputedQuery(embedder, embedder.embed_query(query), None)
    except KenError as exc:  # hybrid search turns this into a keyword-only note, as before
        return _PrecomputedQuery(embedder, None, exc)


def _clean_query(query: str) -> str:
    text = (query or "").strip()
    if not text:
        raise KenError("Empty query.", "Pass what you are looking for, e.g. 'where are tokens refreshed'.")
    return text[:MAX_QUERY_CHARS]


def _opt(value: str | None) -> str | None:
    text = (value or "").strip()
    if len(text) > MAX_FILTER_CHARS or text.count("*") + text.count("?") + text.count("[") > MAX_FILTER_WILDCARDS:
        raise KenError("Filter is too long or has too many wildcards.", "Use a short glob like 'src/api/**'.")
    return text or None


def _symbol_type(value: str | None) -> str | None:
    kind = _opt(value)
    if kind is None:
        return None
    if kind.lower() not in SEARCH_TYPES:
        raise KenError(f"Unknown symbol_type '{kind}'.", f"Use one of: {', '.join(SEARCH_TYPES)}.")
    return kind.lower()


def _freshness_notes(outcome: RefreshOutcome, withheld: int) -> list[str]:
    notes: list[str] = []
    if outcome.refreshed:
        notes.append(f"Re-indexed {outcome.refreshed} changed file(s) before answering.")
    if outcome.locked:
        notes.append("The index is being updated by another ken process; results may be slightly outdated.")
    elif outcome.updating:
        notes.append("The index is updating (changed files are being re-indexed); results may be slightly outdated.")
    elif outcome.stale:
        notes.append(
            f"{outcome.stale} file(s) changed since the last index; results may be outdated. "
            "Ask the user to run `ken add .`."
        )
    if outcome.error:
        notes.append(f"Index refresh issue: {outcome.error}")
    if withheld:
        notes.append(f"{withheld} result(s) withheld: now ignored or contain credentials.")
    return notes


def _search_data(response: SearchResponse, outcome: RefreshOutcome) -> dict[str, Any]:
    data = response.to_json()
    for item in data["results"]:
        item.pop("explain", None)
    data["refreshed_files"] = outcome.refreshed
    data["index_updating"] = outcome.locked or outcome.updating
    return data
