"""Auto-refresh for `ken mcp`: cheap mtime-based stale check, small synchronous re-index under the write lock.

Never blocks an agent call on a big re-index: above `max_files` stale files the answer comes from the
current index with a "N files stale" note. If another ken process holds the write lock, serve as is.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from ken.config import Settings
from ken.errors import IndexLocked, KenError
from ken.ingest.walker import scan
from ken.log import get_logger
from ken.models.embedder import Embedder
from ken.store.db import Index, write_lock
from ken.store.indexer import index_folder

LOCK_WAIT_S = 0.0  # readers never wait for a writer
REFRESH_ROWS_PER_FILE = 50  # phase-2 cap per refreshed file (older pending rows wait for `ken add`)
REFRESH_FAILED = "auto-refresh failed; ask the user to run `ken add .` (details: `ken --debug mcp` log)."
EMBED_FAILED = "changed files are indexed for keyword search only until embedding works (`ken add .`)."
_log = get_logger("mcp.freshness")


@dataclass(frozen=True)
class StaleReport:
    new: tuple[str, ...]
    changed: tuple[str, ...]  # mtime differs from the index (content may still be identical)
    deleted: tuple[str, ...]

    @property
    def count(self) -> int:
        return len(self.new) + len(self.changed) + len(self.deleted)


@dataclass(frozen=True)
class RefreshOutcome:
    stale: int  # files still stale after this call
    refreshed: int = 0  # files re-indexed by this call
    locked: bool = False  # another process is writing: served the current index
    error: str | None = None  # re-index (or its embedding step) failed; served what is on disk
    updating: bool = False  # this server is already refreshing (other tool call): served the current index


def detect_stale(index: Index, settings: Settings) -> StaleReport:
    entries = index.files()
    on_disk = scan(index.root, settings)
    new = sorted(set(on_disk) - set(entries))
    changed = sorted(rel for rel, mtime in on_disk.items() if rel in entries and entries[rel].mtime != mtime)
    deleted = sorted(set(entries) - set(on_disk))
    return StaleReport(new=tuple(new), changed=tuple(changed), deleted=tuple(deleted))


def refresh(index: Index, settings: Settings, embedder: Embedder | None, max_files: int) -> RefreshOutcome:
    """Re-index if at most `max_files` are stale; otherwise just report. `embedder=None` -> report only.

    Writes go through a separate `Index` opened under the write lock: `index` (the server's reader, used by
    concurrent tool calls) is only read here, never mutated or switched.
    """
    stale = detect_stale(index, settings)
    if stale.count == 0:
        return RefreshOutcome(stale=0)
    if embedder is None or stale.count > max_files:
        return RefreshOutcome(stale=stale.count)
    started = time.perf_counter()
    try:
        with write_lock(index.root, timeout_s=LOCK_WAIT_S):
            # fresh meta: a `ken reindex` may have switched dirs before we got the lock
            writer = Index.open(index.root, settings, check_embedder=False)
            # bounded: an old backlog of unembedded rows must not hold the write lock for minutes
            report = index_folder(writer, settings, embedder, embed_limit=max_files * REFRESH_ROWS_PER_FILE)
    except IndexLocked:
        return RefreshOutcome(stale=stale.count, locked=True)
    except KenError as exc:  # details stay in the debug log: messages may carry absolute paths
        _log.warning("auto-refresh failed: %s", exc.message)
        return RefreshOutcome(stale=stale.count, error=REFRESH_FAILED)
    refreshed = len(report.added) + len(report.modified) + len(report.deleted)
    _log.debug("auto-refresh: %d files in %.2fs", refreshed, time.perf_counter() - started)
    if report.embedding_error:
        _log.warning("auto-refresh embedding failed: %s", report.embedding_error)
    return RefreshOutcome(stale=0, refreshed=refreshed, error=EMBED_FAILED if report.embedding_error else None)
