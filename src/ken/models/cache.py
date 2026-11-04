"""Embedding cache keyed by (profile_hash, sha256(embed_text)). Survives reindex and branch switches."""

from __future__ import annotations

import hashlib
import sqlite3
import threading
from array import array
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from ken.models.embedder import Embedder
from ken.models.profiles import profile_hash
from ken.paths import project_cache_dir

DB_NAME = "embeddings.sqlite"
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


def text_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class EmbeddingCache:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute(_SCHEMA)
        self._db.commit()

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
                rows = self._db.execute(
                    f"SELECT text_hash, vector FROM embeddings WHERE profile_hash = ? AND text_hash IN ({marks})",
                    (profile_key, *part),
                )
                found.update((key, _decode(blob)) for key, blob in rows)
        return found

    def put_many(self, profile_key: str, items: Mapping[str, Sequence[float]]) -> None:
        rows = [(profile_key, key, len(vec), _encode(vec)) for key, vec in items.items()]
        with self._lock:
            self._db.executemany("INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?, ?)", rows)
            self._db.commit()

    def count(self, profile_key: str | None = None) -> int:
        with self._lock:
            if profile_key is None:
                return self._db.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
            query = "SELECT COUNT(*) FROM embeddings WHERE profile_hash = ?"
            return self._db.execute(query, (profile_key,)).fetchone()[0]

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def __enter__(self) -> EmbeddingCache:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class CachedEmbedder:
    """Embedder wrapper: only cache misses reach the model. Queries are never cached (privacy)."""

    def __init__(self, inner: Embedder, cache: EmbeddingCache) -> None:
        self.profile = inner.profile
        self._inner = inner
        self._cache = cache
        self._key = profile_hash(inner.profile)
        self._dim: int | None = None
        self.hits = 0
        self.misses = 0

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
        self.hits += len(texts) - len(missing)
        self.misses += len(missing)
        vectors = [known[k] for k in keys]
        if vectors and self._dim is None:
            self._dim = len(vectors[0])
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._inner.embed_query(text)


def _encode(vector: Sequence[float]) -> bytes:
    return array("f", vector).tobytes()


def _decode(blob: bytes) -> list[float]:
    values = array("f")
    values.frombytes(blob)
    return values.tolist()
