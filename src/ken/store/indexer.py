"""Incremental indexing: walk -> diff by content hash -> chunk -> embed (batched) -> replace rows.

Crash safety: rows for a file are always deleted before its new rows are added, files.json is saved
after each flush, and rows whose path is unknown to files.json (a crashed run) are swept as orphans.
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
from ken.store.db import Index
from ken.store.meta import FileEntry, read_meta

FLUSH_CHUNKS = 256  # chunks embedded + written per batch (spans files)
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


def open_or_create(root: Path, settings: Settings, embedder: Embedder) -> Index:
    """Existing index (embedder checked) or a new one sized by the embedder's probe."""
    if read_meta(root) is not None:
        return Index.open(root, settings)
    return Index.create(root, settings, embedder.dim(), getattr(embedder, "backend", settings.embed.backend))


def index_folder(
    index: Index, settings: Settings, embedder: Embedder, *, progress: ProgressFn | None = None
) -> AddReport:
    started = time.perf_counter()
    report = _Run(index, settings, embedder, progress or (lambda rel, status: None))
    with index.write_lock():
        report.run()
    return report.finish(time.perf_counter() - started)


class _Run:
    def __init__(self, index: Index, settings: Settings, embedder: Embedder, progress: ProgressFn) -> None:
        self.index, self.settings, self.embedder, self.progress = index, settings, embedder, progress
        self.entries: dict[str, FileEntry] = {}
        self.batch = _Batch()
        self.added: list[str] = []
        self.modified: list[str] = []
        self.deleted: list[str] = []
        self.unchanged = self.skipped = self.written = 0

    def run(self) -> None:
        self.entries = self.index.files()
        orphans = self.index.indexed_paths() - set(self.entries)
        seen: set[str] = set()
        for source in walk(self.index.root, self.settings, self._on_skip):
            seen.add(source.rel_path)
            previous = self.entries.get(source.rel_path)
            if previous is not None and previous.content_hash == source.content_hash:
                self.unchanged += 1
                self.progress(source.rel_path, "unchanged")
                continue
            (self.modified if previous else self.added).append(source.rel_path)
            self.batch.files.append((source, chunk_file(source, self.settings, self.embedder.profile)))
            if self.batch.chunk_count >= FLUSH_CHUNKS:
                self._flush()
        self._flush()
        self._remove(sorted((set(self.entries) | orphans) - seen))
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

    def _flush(self) -> None:
        if not self.batch.files:
            return
        chunks: list[Chunk] = [c for _, chunked in self.batch.files for c in chunked.chunks]
        vectors = self.embedder.embed_documents([c.embed_text for c in chunks]) if chunks else []
        self.index.delete_files(source.rel_path for source, _ in self.batch.files)
        self.index.add_chunks(chunks, vectors)
        now = time.time()
        for source, chunked in self.batch.files:
            self.entries[source.rel_path] = _entry(source, chunked, now)
            status = "modified" if source.rel_path in self.modified else "added"
            self.progress(source.rel_path, status)
        self.written += len(chunks)
        self.index.save_files(self.entries)  # checkpoint: a crash after this loses nothing already embedded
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
