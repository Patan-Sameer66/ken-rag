"""Tests for FanOutRetriever.

Uses real (but tiny) tmp_path-based LanceDB stores for "other roots" since
FanOutRetriever opens LanceVectorStore/LanceMetadataStore directly by path
(not via dependency injection) — mirrors the pattern in
tests/integration/test_lancedb_store.py.
"""
from __future__ import annotations

from pathlib import Path

from ken_rag.config.defaults import EMBED_DIM
from ken_rag.config.paths import db_path
from ken_rag.domain.models import Chunk, EmbeddedChunk
from ken_rag.registry.fanout_retriever import FanOutRetriever
from ken_rag.store.lancedb_store import LanceVectorStore
from ken_rag.store.metadata_store import LanceMetadataStore
from tests.fakes.fake_embedder import FakeEmbedder
from tests.fakes.in_memory_store import InMemoryVectorStore


def _make_chunk(file_path: str, chunk_index: int, text: str) -> Chunk:
    return Chunk(
        text=text,
        file_path=file_path,
        file_type="py",
        chunk_index=chunk_index,
        content_hash="hash",
        line_start=1,
        line_end=len(text.splitlines()) or 1,
        symbol_name=None,
        chunk_kind="prose",
    )


def _seed_real_store(root: Path, embedder, chunks: list[Chunk], embedder_name: str | None = None) -> None:
    """Create a real tiny LanceDB store at root/.ken/lancedb with *chunks*."""
    lancedb_dir = db_path(root)
    store = LanceVectorStore.open_or_create(str(lancedb_dir), EMBED_DIM)
    embedded = [
        EmbeddedChunk(chunk=c, vector=embedder.embed_texts([c.text])[0]) for c in chunks
    ]
    store.upsert(embedded)

    meta = LanceMetadataStore.open_or_create(str(lancedb_dir))
    meta.set("embedder_name", embedder_name or embedder.model_name)


class _RecordingPrimary:
    """A primary Retriever stub that records calls and returns fixed results."""

    def __init__(self, results):
        self._results = results
        self.calls = []

    def retrieve(self, query, k):
        self.calls.append((query, k))
        return self._results


def test_primary_only_when_other_roots_empty():
    embedder = FakeEmbedder(model_name="fake-embed")
    primary_results = [
        # single result from primary, wrapped as RetrievedChunk via InMemoryVectorStore
    ]
    store = InMemoryVectorStore(dim=EMBED_DIM)
    chunk = _make_chunk("a.py", 0, "def hello(): pass")
    store.upsert([EmbeddedChunk(chunk=chunk, vector=embedder.embed_texts([chunk.text])[0])])
    primary_results = store.search_text("hello", k=5)
    assert primary_results  # sanity: fixture produces a hit

    primary = _RecordingPrimary(primary_results)
    fanout = FanOutRetriever(
        primary=primary, other_roots=[], embedder=embedder, embed_dim=EMBED_DIM
    )

    results = fanout.retrieve("hello", k=5)

    assert primary.calls == [("hello", 5)]
    assert len(results) == 1
    assert results[0].chunk.file_path == "a.py"


def test_chunk_in_other_root_is_surfaced(tmp_path):
    embedder = FakeEmbedder(model_name="fake-embed")

    other_root = tmp_path / "project-b"
    other_root.mkdir()
    unique_chunk = _make_chunk("b.py", 0, "def unique_symbol_xyz(): return 42")
    _seed_real_store(other_root, embedder, [unique_chunk])

    primary = _RecordingPrimary([])  # nothing in the primary index
    fanout = FanOutRetriever(
        primary=primary,
        other_roots=[other_root],
        embedder=embedder,
        embed_dim=EMBED_DIM,
    )

    results = fanout.retrieve("unique_symbol_xyz", k=5)

    assert any(r.chunk.file_path == "b.py" for r in results)


def test_nonexistent_other_root_is_skipped(tmp_path):
    embedder = FakeEmbedder(model_name="fake-embed")
    never_indexed = tmp_path / "never-indexed-project"

    primary = _RecordingPrimary([])
    fanout = FanOutRetriever(
        primary=primary,
        other_roots=[never_indexed],
        embedder=embedder,
        embed_dim=EMBED_DIM,
    )

    # Should not raise, just skip the nonexistent root.
    results = fanout.retrieve("anything", k=5)
    assert results == []


def test_other_root_with_mismatched_embedder_is_skipped(tmp_path):
    embedder = FakeEmbedder(model_name="fake-embed")

    other_root = tmp_path / "project-c"
    other_root.mkdir()
    chunk = _make_chunk("c.py", 0, "def another_unique_symbol_abc(): return 1")
    _seed_real_store(other_root, embedder, [chunk], embedder_name="some-other-embedder")

    primary = _RecordingPrimary([])
    fanout = FanOutRetriever(
        primary=primary,
        other_roots=[other_root],
        embedder=embedder,
        embed_dim=EMBED_DIM,
    )

    results = fanout.retrieve("another_unique_symbol_abc", k=5)

    assert results == []
