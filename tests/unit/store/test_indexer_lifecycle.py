from __future__ import annotations

import dataclasses
import json
import threading
from datetime import timedelta
from pathlib import Path

import pytest

from fakes import FakeEmbedder
from ken.chunk.types import Chunk
from ken.config import load_settings
from ken.errors import EmbedderMismatch, IndexLocked, NoIndex, SchemaMismatch
from ken.models.profiles import get_profile
from ken.store import db as store_db
from ken.store.db import Index, sql_string
from ken.store.indexer import add_folder, index_folder, open_or_create


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "auth.py").write_text(
        "def verify_token(token):\n    return token == 'ok'\n\n\n"
        "class Session:\n    def refresh(self):\n        return 1\n",
        encoding="utf-8",
    )
    (tmp_path / "pkg" / "retry.py").write_text("def with_retries(fn, n=3):\n    return fn()\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# Demo\n\nHow retries and sessions work.\n", encoding="utf-8")
    return tmp_path


@pytest.fixture
def settings():
    return load_settings(env={})


@pytest.fixture
def embedder(settings) -> FakeEmbedder:
    return FakeEmbedder(profile=get_profile(settings.embed.model), dimension=8)


def build(root: Path, settings, embedder):
    return add_folder(root, settings, embedder)


def assert_consistent(index: Index) -> None:
    """Rows per file == chunk ids in files.json; every row has a vector; no unknown paths."""
    entries = index.files()
    assert index.indexed_paths() <= set(entries)
    for rel, entry in entries.items():
        assert index.count(f"rel_path = {sql_string(rel)}") == entry.chunk_count, rel
    assert index.count("vector IS NULL") == 0
    assert index.count() == sum(e.chunk_count for e in entries.values())


def test_add_edit_delete_readd_cycle(repo: Path, settings, embedder) -> None:
    index, report = build(repo, settings, embedder)
    assert sorted(report.added) == ["README.md", "pkg/auth.py", "pkg/retry.py"]
    assert_consistent(index)

    _, again = build(repo, settings, embedder)
    assert again.unchanged == 3 and not again.added and not again.modified and again.chunks_written == 0

    (repo / "pkg" / "retry.py").write_text("def with_backoff(fn):\n    return fn()\n", encoding="utf-8")
    (repo / "pkg" / "auth.py").unlink()
    index, edit = build(repo, settings, embedder)
    assert edit.modified == ("pkg/retry.py",) and edit.deleted == ("pkg/auth.py",)
    assert index.count("rel_path = 'pkg/auth.py'") == 0
    assert_consistent(index)
    texts = index.table.search().select(["text"]).limit(None).to_arrow().column("text").to_pylist()
    assert not any("with_retries" in t for t in texts)

    (repo / "pkg" / "auth.py").write_text("def verify_token(t):\n    return t\n", encoding="utf-8")
    index, readd = build(repo, settings, embedder)
    assert readd.added == ("pkg/auth.py",)
    assert_consistent(index)


def test_fts_finds_identifier_after_add_and_forgets_after_delete(repo: Path, settings, embedder) -> None:
    index, _ = build(repo, settings, embedder)
    hits = index.table.search("verifytoken", query_type="fts").select(["rel_path"]).limit(5).to_list()
    assert {h["rel_path"] for h in hits} == {"pkg/auth.py"}
    (repo / "pkg" / "auth.py").unlink()
    index, _ = build(repo, settings, embedder)
    assert index.table.search("verifytoken", query_type="fts").limit(5).to_list() == []


def test_orphan_rows_from_crashed_run_are_swept(repo: Path, settings, embedder) -> None:
    index, _ = build(repo, settings, embedder)
    ghost = dataclasses.replace(_any_chunk(index), chunk_id="ghost", rel_path="gone/ghost.py")
    index.add_chunks([ghost], [[0.0] * 8])  # rows written, files.json never updated (simulated crash)
    index, _ = build(repo, settings, embedder)
    assert index.count("rel_path = 'gone/ghost.py'") == 0
    assert_consistent(index)


def test_crash_mid_run_then_rerun_recovers(repo: Path, settings, embedder, monkeypatch) -> None:
    with store_db.write_lock(repo):
        index = open_or_create(repo, settings, embedder)
    original = embedder.embed_documents

    def failing(texts):
        raise RuntimeError("ollama died")

    monkeypatch.setattr(embedder, "embed_documents", failing)
    with pytest.raises(RuntimeError):
        index_folder(index, settings, embedder)
    monkeypatch.setattr(embedder, "embed_documents", original)
    assert index.count() > 0 and index.count("vector IS NULL") == index.count()  # phase 1 survived
    index, report = build(repo, settings, embedder)
    assert report.unchanged == 3 and report.embedded == index.count() and report.pending == 0
    assert index.meta.embedding_complete
    assert_consistent(index)


@pytest.mark.filterwarnings("ignore:optimize\\(cleanup_older_than=0\\):UserWarning")  # test-only retention
def test_old_versions_cleaned_after_retention(repo: Path, settings, embedder, monkeypatch) -> None:
    monkeypatch.setattr(store_db, "VERSION_RETENTION", timedelta(microseconds=1))
    for i in range(10):
        (repo / "pkg" / "retry.py").write_text(f"def with_retries():\n    return {i}\n", encoding="utf-8")
        index, _ = build(repo, settings, embedder)
    assert len(index.table.list_versions()) <= 3


def test_embedder_change_refused(repo: Path, settings, embedder) -> None:
    build(repo, settings, embedder)
    other = dataclasses.replace(settings, embed=dataclasses.replace(settings.embed, model="qwen3-embedding:0.6b"))
    with pytest.raises(EmbedderMismatch) as exc:
        Index.open(repo, other)
    assert "ken reindex" in exc.value.fix
    assert Index.open(repo, other, check_embedder=False).meta.embedder == settings.embed.model


def test_schema_mismatch_and_missing_index(repo: Path, settings, embedder) -> None:
    with pytest.raises(NoIndex):
        Index.open(repo, settings)
    build(repo, settings, embedder)
    meta = repo / ".ken" / "meta.json"
    data = json.loads(meta.read_text(encoding="utf-8"))
    meta.write_text(json.dumps({**data, "schema_version": 999}), encoding="utf-8")
    with pytest.raises(SchemaMismatch) as exc:
        Index.open(repo, settings)
    assert "ken reindex" in exc.value.fix


def test_second_writer_gets_index_locked(repo: Path, settings, embedder) -> None:
    index, _ = build(repo, settings, embedder)
    entered, release = threading.Event(), threading.Event()

    def hold() -> None:
        with index.write_lock():
            entered.set()
            release.wait(5)

    holder = threading.Thread(target=hold)
    holder.start()
    entered.wait(5)
    try:
        with pytest.raises(IndexLocked), index.write_lock(timeout_s=0.2):
            pass
    finally:
        release.set()
        holder.join()


def test_dimension_comes_from_embedder(repo: Path, settings) -> None:
    emb = FakeEmbedder(profile=get_profile(settings.embed.model), dimension=13)
    index, _ = build(repo, settings, emb)
    assert index.meta.dim == 13
    vector = index.table.search().select(["vector"]).limit(1).to_arrow().column("vector").to_pylist()[0]
    assert len(vector) == 13


def test_quotes_in_file_names(repo: Path, settings, embedder) -> None:
    name = "it's.md"
    (repo / name).write_text("# Quote\n\nA file with a quote in its name.\n", encoding="utf-8")
    index, _ = build(repo, settings, embedder)
    assert index.count(f"rel_path = {sql_string(name)}") >= 1
    (repo / name).unlink()
    index, report = build(repo, settings, embedder)
    assert name in report.deleted
    assert_consistent(index)


def _any_chunk(index: Index) -> Chunk:
    row = index.table.search().limit(1).to_list()[0]
    fields = {f.name for f in dataclasses.fields(Chunk)}
    return Chunk(**{k: v for k, v in row.items() if k in fields})


# -- regressions from the P4a review -------------------------------------------------------------


def test_crash_between_delete_and_save_then_revert_converges(repo: Path, settings, embedder, monkeypatch) -> None:
    index, _ = build(repo, settings, embedder)
    original_text = (repo / "pkg" / "retry.py").read_text(encoding="utf-8")
    (repo / "pkg" / "retry.py").write_text("def changed():\n    return 2\n", encoding="utf-8")
    original_add = Index.add_chunks

    def crash_after_delete(self, chunks, vectors):
        raise RuntimeError("power cut")

    monkeypatch.setattr(Index, "add_chunks", crash_after_delete)
    with pytest.raises(RuntimeError), store_db.write_lock(repo):
        index_folder(Index.open(repo, settings), settings, embedder)
    monkeypatch.setattr(Index, "add_chunks", original_add)
    (repo / "pkg" / "retry.py").write_text(original_text, encoding="utf-8")  # user reverts the edit
    index, report = build(repo, settings, embedder)
    assert "pkg/retry.py" in report.added  # re-indexed, not wrongly "unchanged" with missing rows
    assert_consistent(index)


def test_corrupt_files_json_recovers(repo: Path, settings, embedder) -> None:
    build(repo, settings, embedder)
    (repo / ".ken" / "index" / "files.json").write_text("{not json", encoding="utf-8")
    index, report = build(repo, settings, embedder)
    assert len(report.added) == 3
    assert_consistent(index)


def test_transiently_unreadable_file_is_not_deleted(repo: Path, settings, embedder, monkeypatch) -> None:
    build(repo, settings, embedder)
    import ken.store.indexer as indexer

    real_walk = indexer.walk

    def flaky_walk(root, settings, on_skip=None):
        for source in real_walk(root, settings, on_skip):
            if source.rel_path == "pkg/auth.py":
                on_skip(source.rel_path, "unreadable: sharing violation")
                continue
            yield source

    monkeypatch.setattr(indexer, "walk", flaky_walk)
    index, report = build(repo, settings, embedder)
    assert report.deleted == () and index.count("rel_path = 'pkg/auth.py'") > 0


def test_create_replaces_table_left_by_crashed_create(repo: Path, settings) -> None:
    with store_db.write_lock(repo):
        Index.create(repo, settings, dim=4, backend="ollama")
    (repo / ".ken" / "meta.json").unlink()  # crash before the marker
    emb = FakeEmbedder(profile=get_profile(settings.embed.model), dimension=9)
    index, _ = build(repo, settings, emb)
    assert index.meta.dim == 9
    assert_consistent(index)


def test_readers_never_create_tables(repo: Path, settings, embedder) -> None:
    build(repo, settings, embedder)
    import shutil

    shutil.rmtree(repo / ".ken" / "index")
    with pytest.raises(SchemaMismatch):
        Index.open(repo, settings).count()
    assert not (repo / ".ken" / "index" / "chunks.lance").exists()  # connect may make the dir, never a table


# -- P4b progressive embedding ------------------------------------------------------------------


def test_ollama_down_keeps_keyword_index_and_resumes(repo: Path, settings, embedder, monkeypatch) -> None:
    from ken.errors import OllamaNotRunning

    original = embedder.embed_documents

    def down(texts):
        raise OllamaNotRunning("Cannot reach Ollama.")

    monkeypatch.setattr(embedder, "embed_documents", down)
    index, report = build(repo, settings, embedder)
    assert report.embedding_error and report.pending == index.count() > 0
    assert not index.meta.embedding_complete
    hits = index.table.search("verifytoken", query_type="fts").select(["rel_path"]).limit(5).to_list()
    assert hits, "keyword search must work before any vector exists"
    monkeypatch.setattr(embedder, "embed_documents", original)
    index, report = build(repo, settings, embedder)
    assert report.pending == 0 and report.embedded > 0 and index.meta.embedding_complete
    assert_consistent(index)


def test_embedding_runs_in_batches(repo: Path, settings, embedder, monkeypatch) -> None:
    import ken.store.indexer as indexer

    monkeypatch.setattr(indexer, "EMBED_BATCH", 2)
    seen: list[tuple[int, int]] = []
    with store_db.write_lock(repo):
        index = open_or_create(repo, settings, embedder)
        report = index_folder(index, settings, embedder, embed_progress=lambda d, t: seen.append((d, t)))
    assert report.pending == 0 and len(seen) >= 2 and seen[-1][0] == seen[-1][1] == index.count()


def test_embed_limit_leaves_rest_pending(repo: Path, settings, embedder) -> None:
    from ken.store.indexer import embed_pending

    index, _ = add_folder(repo, settings, embedder)
    total = index.count()
    index.table.update(where="true", values={"vector": None})  # simulate an old unembedded backlog
    assert embed_pending(index, embedder, limit=1) == 1
    assert index.count("vector IS NULL") == total - 1
    assert embed_pending(index, embedder) == total - 1
