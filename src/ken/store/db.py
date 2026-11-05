"""The on-disk index: `.ken/meta.json` + `.ken/<active_index>/` (LanceDB) + `.ken/files.json`.

Readers (`status`, `list`, `mcp`, `search`) only ever open the table; only `create` makes one.
"""

from __future__ import annotations

import dataclasses
import os
import time
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path

import filelock

os.environ.setdefault("LANCE_LOG", "error")  # lance's Rust logger otherwise prints deprecation chatter to stderr

import lancedb
from lancedb.index import FTS

from ken import __version__
from ken.chunk.types import Chunk
from ken.config import Settings
from ken.errors import EmbedderMismatch, IndexLocked, KenError, NoIndex, SchemaMismatch
from ken.models.profiles import get_profile, profile_hash
from ken.paths import ken_dir
from ken.store.meta import FileEntry, Meta, read_files, read_meta, write_files, write_meta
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
    def __init__(self, root: Path, meta: Meta) -> None:
        self.root = root
        self.meta = meta
        self._db = lancedb.connect(ken_dir(root) / meta.active_index, read_consistency_interval=timedelta(0))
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
    def create(cls, root: Path, settings: Settings, dim: int, backend: str) -> Index:
        """Fresh index. Call under `write_lock(root)`. Any table left by a crashed create is replaced."""
        if dim <= 0:
            raise KenError(f"Embedder reported an invalid vector size ({dim}).")
        meta = Meta(
            schema_version=SCHEMA_VERSION,
            embedder=settings.embed.model,
            backend=backend,
            profile_hash=expected_profile_hash(settings, backend),
            dim=dim,
            active_index=DEFAULT_INDEX_DIR,
            embedding_complete=True,
            created_at=time.time(),
            ken_version=__version__,
        )
        index = cls(root, meta)
        index._table = index._db.create_table(TABLE_NAME, schema=chunk_schema(dim), mode="overwrite")
        write_meta(root, meta)  # the marker is written last: a half-created index is never "found"
        return index

    def update_meta(self, **changes: object) -> None:
        """Read-modify-write of meta.json from disk (callers hold the write lock)."""
        current = read_meta(self.root) or self.meta
        self.meta = dataclasses.replace(current, **changes)
        write_meta(self.root, self.meta)

    @contextmanager
    def write_lock(self, timeout_s: float = DEFAULT_LOCK_TIMEOUT_S) -> Iterator[None]:
        with write_lock(self.root, timeout_s):
            yield

    # -- files.json ---------------------------------------------------------------------------

    def files(self) -> dict[str, FileEntry]:
        return read_files(self.root)

    def save_files(self, entries: dict[str, FileEntry]) -> None:
        write_files(self.root, entries)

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

    def refresh(self) -> None:
        """Bring the FTS index up to date and drop table versions older than VERSION_RETENTION."""
        table = self.table
        if not table.count_rows():
            return
        if not any(_FTS_COLUMN in idx.columns for idx in table.list_indices()):
            table.create_index(_FTS_COLUMN, config=FTS(), replace=True)
        table.optimize(cleanup_older_than=VERSION_RETENTION)


def expected_profile_hash(settings: Settings, backend: str | None = None) -> str:
    profile = get_profile(settings.embed.model, settings.embedder_profiles)
    return profile_hash(profile, backend or settings.embed.backend)


def sql_string(value: str) -> str:
    """SQL string literal for LanceDB filters (file names may contain quotes)."""
    return "'" + value.replace("'", "''") + "'"
