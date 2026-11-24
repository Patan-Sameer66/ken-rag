"""Embedding cache keyed by (backend+profile hash, sha256(embed_text)). Survives reindex and branch switches.

The cache is disposable: a corrupt file is deleted and rebuilt rather than failing an index run.
"""

from __future__ import annotations

import hashlib
import sqlite3
import threading
from array import array
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from ken.errors import KenError
from ken.log import get_logger
from ken.models.embedder import Embedder
from ken.models.profiles import profile_hash
from ken.paths import project_cache_dir

DB_NAME = "embeddings.sqlite"
BUSY_TIMEOUT_S = 10.0
_SQL_BATCH = 500  # stay well under SQLite's bound-parameter limit

_SCHEMA = """
CREATE TABLE IF NOT EXISTS embeddings (
    profile_hash TEXT NOT NULL,
    text_hash    TEXT NOT NULL,
    dim          INTEGER NOT NULL,
    vector       BLOB NOT NULL,
    PRIMARY KEY (profile_hash, text_hash)
) WITHOUT ROWID
"""

_log = get_logger("cache")


def text_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class EmbeddingCache:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.Lock()
        try:
            self._db = _open(path)
        except sqlite3.OperationalError as exc:  # locked / unopenable: a healthy cache must not be wiped
            raise _guarded_error(exc) from exc
        except sqlite3.DatabaseError as exc:  # corrupt / not a database: the cache is disposable
            _log.warning("embedding cache %s unreadable (%s); rebuilding", path, exc)
            _remove(path)
            self._db = _guarded(lambda: _open(path))

    @classmethod
    def for_project(cls, root: Path) -> EmbeddingCache:
        return cls(project_cache_dir(root) / DB_NAME)

    def get_many(self, profile_key: str, keys: Iterable[str]) -> dict[str, list[float]]:
        found: dict[str, list[float]] = {}
        unique = list(dict.fromkeys(keys))
        with self._lock:
            for start in range(0, len(unique), _SQL_BATCH):
                part = unique[start : start + _SQL_BATCH]
                marks = ",".join("?" * len(part))
                sql = f"SELECT text_hash, vector FROM embeddings WHERE profile_hash = ? AND text_hash IN ({marks})"
                rows = _guarded(lambda sql=sql, part=part: self._db.execute(sql, (profile_key, *part)).fetchall())
                found.update((key, _decode(blob)) for key, blob in rows)
        return found

    def put_many(self, profile_key: str, items: Mapping[str, Sequence[float]]) -> None:
        rows = [(profile_key, key, len(vec), _encode(vec)) for key, vec in items.items()]
        with self._lock:
            _guarded(lambda: self._write(rows))

    def count(self, profile_key: str | None = None) -> int:
        if profile_key is None:
            sql, params = "SELECT COUNT(*) FROM embeddings", ()
        else:
            sql, params = "SELECT COUNT(*) FROM embeddings WHERE profile_hash = ?", (profile_key,)
        with self._lock:
            return int(_guarded(lambda: self._db.execute(sql, params).fetchone()[0]))

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def __enter__(self) -> EmbeddingCache:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _write(self, rows: list[tuple[str, str, int, bytes]]) -> None:
        with self._db:  # transaction: commit or roll back
            self._db.executemany("INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?, ?)", rows)


class CachedEmbedder:
    """Embedder wrapper: only cache misses reach the model. Queries are never cached (privacy)."""

    def __init__(self, inner: Embedder, cache: EmbeddingCache) -> None:
        self.profile = inner.profile
        self.backend = getattr(inner, "backend", "ollama")
        self._inner = inner
        self._cache = cache
        self._key = profile_hash(inner.profile, self.backend)
        self._stats_lock = threading.Lock()
        self._dim: int | None = None
        self.hits = 0  # lookups served from cache (duplicates in one call count as hits)
        self.misses = 0  # unique texts sent to the model

    def dim(self) -> int:
        if self._dim is None:
            self._dim = self._inner.dim()
        return self._dim

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        keys = [text_key(t) for t in texts]
        known = self._cache.get_many(self._key, keys)
        missing = {k: t for k, t in zip(keys, texts, strict=True) if k not in known}
        if missing:
            fresh = dict(zip(missing, self._inner.embed_documents(list(missing.values())), strict=True))
            self._cache.put_many(self._key, fresh)
            known = {**known, **fresh}
        with self._stats_lock:
            self.hits += len(texts) - len(missing)
            self.misses += len(missing)
        vectors = [known[k] for k in keys]
        if vectors and self._dim is None:
            self._dim = len(vectors[0])
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._inner.embed_query(text)


def _open(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(path, check_same_thread=False, timeout=BUSY_TIMEOUT_S)
    try:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute(_SCHEMA)
        db.commit()
    except sqlite3.Error:
        db.close()
        raise
    return db


def _guarded(operation):
    try:
        return operation()
    except sqlite3.Error as exc:
        raise _guarded_error(exc) from exc


def _guarded_error(exc: sqlite3.Error) -> KenError:
    return KenError(
        f"Embedding cache error: {exc}",
        "Close other ken processes and retry; delete .ken/cache/ to reset the cache.",
    )


def _remove(path: Path) -> None:
    for suffix in ("", "-wal", "-shm"):
        candidate = path.with_name(path.name + suffix)
        try:
            candidate.unlink(missing_ok=True)
        except OSError as exc:
            raise KenError(f"Cannot reset corrupt embedding cache {candidate}: {exc}") from exc


def _encode(vector: Sequence[float]) -> bytes:
    return array("f", vector).tobytes()


def _decode(blob: bytes) -> list[float]:
    values = array("f")
    values.frombytes(blob)
    return values.tolist()
