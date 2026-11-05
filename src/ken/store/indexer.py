"""Incremental indexing: walk -> diff by content hash -> chunk -> embed (batched) -> replace rows.

Crash safety per flush: (1) drop the batch's files from files.json and save it, (2) delete their rows,
(3) add new rows, (4) record new entries and save. A crash anywhere leaves those files absent from
files.json, so the next run re-indexes them; leftover rows are found because the row count no longer
matches files.json and swept as orphans.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from ken.chunk.assemble import chunk_file
from ken.chunk.types import Chunk, ChunkedFile
from ken.config import Settings
from ken.ingest.git import repo_info
from ken.ingest.types import SourceFile
from ken.ingest.walker import walk
from ken.log import get_logger
from ken.models.embedder import Embedder
from ken.store.db import Index, write_lock
from ken.store.meta import FileEntry, read_meta

FLUSH_CHUNKS = 256  # chunks embedded + written per batch (spans files)
TRANSIENT_SKIPS = ("unreadable",)  # skip reasons that must not delete an indexed file
ProgressFn = Callable[[str, str], None]  # (rel_path, status: added | modified | unchanged | deleted | skipped)

_log = get_logger("store.indexer")


@dataclass(frozen=True)
class AddReport:
    added: tuple[str, ...]
    modified: tuple[str, ...]
    deleted: tuple[str, ...]
    unchanged: int
    skipped: int
    chunks_written: int
    warnings: tuple[str, ...]
    fallback_files: tuple[str, ...]
    seconds: float


@dataclass
class _Batch:
    files: list[tuple[SourceFile, ChunkedFile]] = field(default_factory=list)

    @property
    def chunk_count(self) -> int:
        return sum(len(c.chunks) for _, c in self.files)


def add_folder(
    root: Path,
    settings: Settings,
    embedder: Embedder,
    *,
    progress: ProgressFn | None = None,
    before_index: Callable[[Index], None] | None = None,
) -> tuple[Index, AddReport]:
    """`ken add`: lock, open or create the index, index incrementally. One writer at a time."""
    with write_lock(root):
        index = open_or_create(root, settings, embedder)
        if before_index is not None:
            before_index(index)
        return index, index_folder(index, settings, embedder, progress=progress)


def open_or_create(root: Path, settings: Settings, embedder: Embedder) -> Index:
    """Existing index (embedder checked) or a new one sized by the embedder's probe. Hold the lock."""
    if read_meta(root) is not None:
        return Index.open(root, settings)
    return Index.create(root, settings, embedder.dim(), getattr(embedder, "backend", settings.embed.backend))


def index_folder(
    index: Index, settings: Settings, embedder: Embedder, *, progress: ProgressFn | None = None
) -> AddReport:
    """Index incrementally. The caller must hold `write_lock(index.root)` (see `add_folder`)."""
    started = time.perf_counter()
    run = _Run(index, settings, embedder, progress or (lambda rel, status: None))
    run.run()
    return run.finish(time.perf_counter() - started)


class _Run:
    def __init__(self, index: Index, settings: Settings, embedder: Embedder, progress: ProgressFn) -> None:
        self.index, self.settings, self.embedder, self.progress = index, settings, embedder, progress
        self.entries: dict[str, FileEntry] = {}
        self.batch = _Batch()
        self.added: list[str] = []
        self.modified: list[str] = []
        self.modified_set: set[str] = set()
        self.deleted: list[str] = []
        self.kept: set[str] = set()  # transiently unreadable: keep what is indexed
        self.unchanged = self.skipped = self.written = 0

    def run(self) -> None:
        self.entries = self.index.files()
        orphans = self._orphans()
        seen: set[str] = set()
        for source in walk(self.index.root, self.settings, self._on_skip):
            seen.add(source.rel_path)
            previous = self.entries.get(source.rel_path)
            if previous is not None and previous.content_hash == source.content_hash:
                self.unchanged += 1
                self.progress(source.rel_path, "unchanged")
                continue
            if previous is None:
                self.added.append(source.rel_path)
            else:
                self.modified.append(source.rel_path)
                self.modified_set.add(source.rel_path)
            self.batch.files.append((source, chunk_file(source, self.settings, self.embedder.profile)))
            if self.batch.chunk_count >= FLUSH_CHUNKS:
                self._flush()
        self._flush()
        self._remove(sorted((set(self.entries) | orphans) - seen - self.kept))
        self.index.refresh()
        self.index.update_meta(indexed_at=time.time(), git_commit=repo_info(self.index.root).head)

    def finish(self, seconds: float) -> AddReport:
        changed = [self.entries[r] for r in (*self.added, *self.modified) if r in self.entries]
        return AddReport(
            added=tuple(self.added),
            modified=tuple(self.modified),
            deleted=tuple(self.deleted),
            unchanged=self.unchanged,
            skipped=self.skipped,
            chunks_written=self.written,
            warnings=tuple(w for e in changed for w in e.warnings),
            fallback_files=tuple(e.rel_path for e in changed if e.used_fallback),
            seconds=seconds,
        )

    def _orphans(self) -> set[str]:
        """Rows for paths files.json does not know. Only scans when counts disagree (rare: after a crash)."""
        expected = sum(e.chunk_count for e in self.entries.values())
        if self.index.count() == expected:
            return set()
        _log.info("row count differs from files.json; sweeping orphan rows")
        return self.index.indexed_paths() - set(self.entries)

    def _flush(self) -> None:
        if not self.batch.files:
            return
        chunks: list[Chunk] = [c for _, chunked in self.batch.files for c in chunked.chunks]
        vectors = self.embedder.embed_documents([c.embed_text for c in chunks]) if chunks else []
        paths = [source.rel_path for source, _ in self.batch.files]
        for rel in paths:  # checkpoint-before: a crash below leaves these files "unknown" -> re-indexed
            self.entries.pop(rel, None)
        self.index.save_files(self.entries)
        self.index.delete_files(paths)
        self.index.add_chunks(chunks, vectors)
        now = time.time()
        for source, chunked in self.batch.files:
            self.entries[source.rel_path] = _entry(source, chunked, now)
            self.progress(source.rel_path, "modified" if source.rel_path in self.modified_set else "added")
        self.written += len(chunks)
        self.index.save_files(self.entries)
        self.batch = _Batch()

    def _remove(self, rel_paths: list[str]) -> None:
        if not rel_paths:
            return
        self.index.delete_files(rel_paths)
        for rel in rel_paths:
            if self.entries.pop(rel, None) is not None:
                self.deleted.append(rel)
                self.progress(rel, "deleted")
        self.index.save_files(self.entries)

    def _on_skip(self, rel_path: str, reason: str) -> None:
        self.skipped += 1
        if reason.startswith(TRANSIENT_SKIPS) and rel_path in self.entries:
            self.kept.add(rel_path)
        _log.debug("skip %s: %s", rel_path, reason)
        self.progress(rel_path, "skipped")


def _entry(source: SourceFile, chunked: ChunkedFile, now: float) -> FileEntry:
    return FileEntry(
        rel_path=source.rel_path,
        content_hash=source.content_hash,
        mtime=source.mtime,
        kind=source.kind,
        language=source.language,
        chunk_ids=tuple(c.chunk_id for c in chunked.chunks),
        used_fallback=chunked.used_fallback,
        warnings=chunked.warnings,
        indexed_at=now,
    )
