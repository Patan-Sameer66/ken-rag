"""The on-disk index: `.ken/meta.json` + `.ken/<active_index>/` (LanceDB) + `.ken/files.json`.

Readers (`status`, `list`, `mcp`, `search`) only ever open the table; only `create` makes one.
"""

from __future__ import annotations

import dataclasses
import os
import shutil
import time
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path

import filelock
import pyarrow as pa

os.environ.setdefault("LANCE_LOG", "error")  # lance's Rust logger otherwise prints deprecation chatter to stderr

import lancedb
from lancedb.index import FTS

from ken import __version__
from ken.chunk.types import Chunk
from ken.config import Settings
from ken.errors import EmbedderMismatch, IndexLocked, KenError, NoIndex, SchemaMismatch
from ken.models.profiles import get_profile, profile_hash
from ken.paths import ken_dir
from ken.store.meta import FILES_NAME, FileEntry, Meta, read_files, read_meta, write_files, write_meta
from ken.store.schema import SCHEMA_VERSION, TABLE_NAME, chunk_rows, chunk_schema

LOCK_NAME = "write.lock"
DEFAULT_INDEX_DIR = "index"
DEFAULT_LOCK_TIMEOUT_S = 5.0
_DELETE_BATCH = 200
_FTS_COLUMN = "search_text"
# Old table versions are deleted only after this long: readers (e.g. `ken mcp`) may still be on one.
VERSION_RETENTION = timedelta(minutes=5)


@contextmanager
def write_lock(root: Path, timeout_s: float = DEFAULT_LOCK_TIMEOUT_S) -> Iterator[None]:
    """Cross-process writer lock at `.ken/write.lock` (creates `.ken/` if needed)."""
    ken_dir(root).mkdir(parents=True, exist_ok=True)
    lock = filelock.FileLock(str(ken_dir(root) / LOCK_NAME), timeout=timeout_s)
    try:
        lock.acquire()
    except filelock.Timeout as exc:
        raise IndexLocked("Another ken process is updating this index.") from exc
    try:
        yield
    finally:
        lock.release()


class Index:
    def __init__(self, root: Path, meta: Meta, *, persist_meta: bool = True) -> None:
        self.root = root
        self.meta = meta
        self.persist_meta = persist_meta  # False while a reindex builds a not-yet-active index
        self.directory = ken_dir(root) / meta.active_index
        _migrate_legacy_files_json(root, self.directory)
        self._db = lancedb.connect(self.directory, read_consistency_interval=timedelta(0))
        self._table: lancedb.table.Table | None = None

    # -- lifecycle ----------------------------------------------------------------------------

    @classmethod
    def open(cls, root: Path, settings: Settings, *, check_embedder: bool = True) -> Index:
        meta = read_meta(root)
        if meta is None:
            raise NoIndex(f"No ken index at {root}.")
        if check_embedder and meta.profile_hash != expected_profile_hash(settings, meta.backend):
            raise EmbedderMismatch(meta.embedder, settings.embed.model)
        return cls(root, meta)

    @classmethod
    def create(
        cls,
        root: Path,
        settings: Settings,
        dim: int,
        backend: str,
        *,
        active_index: str = DEFAULT_INDEX_DIR,
        activate: bool = True,
    ) -> Index:
        """Fresh index. Call under `write_lock(root)`. Any table left by a crashed create is replaced.

        With activate=False (reindex) meta.json is not touched until the caller switches to it.
        """
        if dim <= 0:
            raise KenError(f"Embedder reported an invalid vector size ({dim}).")
        meta = Meta(
            schema_version=SCHEMA_VERSION,
            embedder=settings.embed.model,
            backend=backend,
            profile_hash=expected_profile_hash(settings, backend),
            dim=dim,
            active_index=active_index,
            embedding_complete=True,
            created_at=time.time(),
            ken_version=__version__,
        )
        index = cls(root, meta, persist_meta=activate)
        index._table = index._db.create_table(TABLE_NAME, schema=chunk_schema(dim), mode="overwrite")
        index.save_files({})
        if activate:
            write_meta(root, meta)  # the marker is written last: a half-created index is never "found"
        return index

    def update_meta(self, **changes: object) -> None:
        """Read-modify-write of meta.json from disk (callers hold the write lock)."""
        if not self.persist_meta:
            self.meta = dataclasses.replace(self.meta, **changes)
            return
        current = read_meta(self.root) or self.meta
        self.meta = dataclasses.replace(current, **changes)
        write_meta(self.root, self.meta)

    def activate(self, **carry: object) -> None:
        """Make this (reindexed) index the live one: a single atomic meta.json write."""
        self.meta = dataclasses.replace(self.meta, **carry)
        self.persist_meta = True
        write_meta(self.root, self.meta)

    def reopen_if_switched(self) -> bool:
        """Long-lived readers call this before queries: follow a reindex switch to the new dir."""
        try:
            current = read_meta(self.root)
        except (OSError, KenError):  # momentarily unreadable (Windows replace window): keep serving
            return False
        if current is None:
            raise NoIndex(f"The ken index at {self.root} was removed.")
        if current.active_index == self.meta.active_index:
            self.meta = current
            return False
        fresh = Index(self.root, current)  # only swap in once the new connection exists
        self.meta, self.directory, self._db, self._table = fresh.meta, fresh.directory, fresh._db, None
        return True

    @contextmanager
    def write_lock(self, timeout_s: float = DEFAULT_LOCK_TIMEOUT_S) -> Iterator[None]:
        with write_lock(self.root, timeout_s):
            yield

    # -- files.json ---------------------------------------------------------------------------

    def files(self) -> dict[str, FileEntry]:
        return read_files(self.directory)

    def save_files(self, entries: dict[str, FileEntry]) -> None:
        write_files(self.directory, entries)

    # -- rows ---------------------------------------------------------------------------------

    @property
    def table(self) -> lancedb.table.Table:
        if self._table is None:
            try:
                self._table = self._db.open_table(TABLE_NAME)
            except (ValueError, FileNotFoundError, OSError) as exc:
                raise SchemaMismatch(f"Index data is missing or unreadable ({exc}).") from exc
        return self._table

    def count(self, where: str | None = None) -> int:
        return self.table.count_rows(where)

    def indexed_paths(self) -> set[str]:
        if not self.count():
            return set()
        data = self.table.search().select(["rel_path"]).limit(None).to_arrow()  # no pylance dependency
        return set(data.column("rel_path").to_pylist())

    def add_chunks(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float] | None]) -> None:
        if chunks:
            self.table.add(chunk_rows(chunks, vectors, chunk_schema(self.meta.dim)))

    def delete_files(self, rel_paths: Iterable[str]) -> None:
        paths = sorted(set(rel_paths))
        for start in range(0, len(paths), _DELETE_BATCH):
            quoted = ", ".join(sql_string(p) for p in paths[start : start + _DELETE_BATCH])
            self.table.delete(f"rel_path IN ({quoted})")

    def set_vectors(self, chunk_ids: Sequence[str], vectors: Sequence[Sequence[float]]) -> None:
        """Fill vectors of existing rows (progressive embedding); other columns are untouched."""
        if not chunk_ids:
            return
        schema = pa.schema(
            [pa.field("chunk_id", pa.string(), nullable=False), chunk_schema(self.meta.dim).field("vector")]
        )
        columns = {"chunk_id": list(chunk_ids), "vector": [list(v) for v in vectors]}
        try:
            update = pa.Table.from_pydict(columns, schema=schema)
            self.table.merge_insert("chunk_id").when_matched_update_all().execute(update)
        except (pa.ArrowException, OSError, RuntimeError, ValueError, TypeError) as exc:
            fix = "Run `ken add .` again; if it persists, `ken reindex`."
            raise KenError(f"Could not store embeddings: {exc}", fix) from exc

    def pending(self, limit: int) -> tuple[list[str], list[str]]:
        """(chunk_ids, embed_texts) of rows still waiting for a vector."""
        rows = self.table.search().where("vector IS NULL").select(["chunk_id", "embed_text"]).limit(limit).to_arrow()
        return rows.column("chunk_id").to_pylist(), rows.column("embed_text").to_pylist()

    def refresh(self) -> None:
        """Bring the FTS index up to date and drop table versions older than VERSION_RETENTION."""
        table = self.table
        if not table.count_rows():
            return
        if not any(_FTS_COLUMN in idx.columns for idx in table.list_indices()):
            table.create_index(_FTS_COLUMN, config=FTS(), replace=True)
        table.optimize(cleanup_older_than=VERSION_RETENTION)


def remove_stale_index_dirs(root: Path, active: str) -> list[str]:
    """Best-effort removal of inactive index dirs (old reindex targets, crashed creates).

    A dir is kept until it has been untouched for VERSION_RETENTION, so a reader that opened it before a
    reindex switch (e.g. `ken mcp`) keeps working until it notices the switch and reopens.
    """
    left: list[str] = []
    cutoff = time.time() - VERSION_RETENTION.total_seconds()
    for candidate in ken_dir(root).glob("index*"):
        if candidate.name == active or not candidate.is_dir() or candidate.name.endswith(".dead"):
            continue
        if _last_modified(candidate) > cutoff:
            left.append(candidate.name)
            continue
        doomed = candidate.with_name(f"{candidate.name}.dead")
        try:  # rename first: it fails as a whole if any file is open, so a live dir is never half-deleted
            candidate.rename(doomed)
        except OSError:
            left.append(candidate.name)
            continue
        shutil.rmtree(doomed, ignore_errors=True)
    for leftover in ken_dir(root).glob("index*.dead"):  # finish earlier interrupted deletes
        shutil.rmtree(leftover, ignore_errors=True)
    return left


def _migrate_legacy_files_json(root: Path, directory: Path) -> None:
    """Pre-P4b indexes kept files.json at `.ken/`; it now lives in the index dir."""
    legacy = ken_dir(root) / FILES_NAME
    if not legacy.is_file():
        return
    try:
        if (directory / FILES_NAME).exists():
            legacy.unlink()
        elif directory.is_dir():
            os.replace(legacy, directory / FILES_NAME)
    except OSError:
        pass  # a later open retries; worst case the index re-chunks (vectors come from the cache)


def _last_modified(directory: Path) -> float:
    try:
        return max((p.stat().st_mtime for p in directory.rglob("*")), default=directory.stat().st_mtime)
    except OSError:
        return time.time()


def expected_profile_hash(settings: Settings, backend: str | None = None) -> str:
    profile = get_profile(settings.embed.model, settings.embedder_profiles)
    return profile_hash(profile, backend or settings.embed.backend)


def sql_string(value: str) -> str:
    """SQL string literal for LanceDB filters (file names may contain quotes)."""
    return "'" + value.replace("'", "''") + "'"
