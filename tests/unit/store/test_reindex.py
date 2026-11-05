from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from fakes import FakeEmbedder
from ken.cli.app import app
from ken.config import load_settings
from ken.errors import KenError, OllamaNotRunning
from ken.models.cache import CachedEmbedder, EmbeddingCache
from ken.models.profiles import get_profile
from ken.paths import ken_dir
from ken.store.db import Index
from ken.store.indexer import add_folder
from ken.store.reindex import reindex_folder


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "a.py").write_text("def alpha():\n    return 1\n", encoding="utf-8")
    (tmp_path / "b.md").write_text("# B\n\nSome docs about alpha.\n", encoding="utf-8")
    return tmp_path


def fake(settings, dim: int = 8) -> FakeEmbedder:
    return FakeEmbedder(profile=get_profile(settings.embed.model), dimension=dim)


def index_dirs(root: Path) -> list[str]:
    return sorted(p.name for p in ken_dir(root).glob("index*") if p.is_dir())


def test_reindex_switches_embedder_atomically(repo: Path) -> None:
    settings = load_settings(env={})
    add_folder(repo, settings, fake(settings))
    switched = dataclasses.replace(settings, embed=dataclasses.replace(settings.embed, model="qwen3-embedding:0.6b"))
    _, report, left = reindex_folder(repo, switched, fake(switched, dim=12))
    assert left == ["index"]  # old dir retained for readers until VERSION_RETENTION passes
    reopened = Index.open(repo, switched)  # embedder check passes against the new meta
    assert reopened.meta.dim == 12 and reopened.meta.embedder == "qwen3-embedding:0.6b"
    assert reopened.count() > 0 and reopened.count("vector IS NULL") == 0
    assert set(reopened.files()) == {"a.py", "b.md"} and report.pending == 0


def test_failed_reindex_keeps_old_index_live(repo: Path, monkeypatch) -> None:
    settings = load_settings(env={})
    add_folder(repo, settings, fake(settings))
    before = json.loads((ken_dir(repo) / "meta.json").read_text(encoding="utf-8"))
    broken = fake(settings)

    def down(texts):
        raise OllamaNotRunning("Cannot reach Ollama.")

    monkeypatch.setattr(broken, "embed_documents", down)
    with pytest.raises(KenError, match="Reindex stopped") as exc:
        reindex_folder(repo, settings, broken)
    assert "still active" in exc.value.fix
    assert json.loads((ken_dir(repo) / "meta.json").read_text(encoding="utf-8")) == before
    assert index_dirs(repo) == ["index"]
    assert Index.open(repo, settings).count("vector IS NULL") == 0


def test_second_reindex_reuses_embedding_cache(repo: Path) -> None:
    settings = load_settings(env={})
    inner = fake(settings)
    with EmbeddingCache.for_project(repo) as cache:
        add_folder(repo, settings, CachedEmbedder(inner, cache))
        calls_after_add = len(inner.calls)
        reindex_folder(repo, settings, CachedEmbedder(inner, cache))
        assert len(inner.calls) == calls_after_add  # every vector came from the cache


def test_reindex_recovers_from_schema_mismatch(repo: Path) -> None:
    settings = load_settings(env={})
    add_folder(repo, settings, fake(settings))
    meta_file = ken_dir(repo) / "meta.json"
    meta_file.write_text(json.dumps({**json.loads(meta_file.read_text()), "schema_version": 0}), encoding="utf-8")
    index, _, _ = reindex_folder(repo, settings, fake(settings))
    assert Index.open(repo, settings).meta.schema_version == index.meta.schema_version


def test_reindex_cli(repo: Path, monkeypatch) -> None:
    monkeypatch.chdir(repo)
    monkeypatch.setattr("ken.cli.commands.add.create_embedder", lambda s: fake(s))
    runner = CliRunner()
    assert runner.invoke(app, ["add", "."], catch_exceptions=False).exit_code == 0
    result = runner.invoke(app, ["reindex"], catch_exceptions=False)
    assert result.exit_code == 0 and "Rebuilding" in result.output and "2 new" in result.output


@pytest.mark.filterwarnings(r"ignore:optimize\(cleanup_older_than=0\):UserWarning")  # test-only retention
def test_reindex_while_reader_holds_old_table(repo: Path, monkeypatch) -> None:
    from datetime import timedelta

    from ken.store import db as store_db

    settings = load_settings(env={})
    add_folder(repo, settings, fake(settings))
    reader = Index.open(repo, settings)
    before = reader.count()
    _, _, left = reindex_folder(repo, settings, fake(settings))
    assert left == ["index"]  # retained: a reader may still be on it
    assert reader.count() == before  # the old reader keeps working on the old dir
    assert reader.reopen_if_switched() and reader.meta.active_index != "index"
    assert reader.count() == before  # and follows the switch
    monkeypatch.setattr(store_db, "VERSION_RETENTION", timedelta(0))
    add_folder(repo, settings, fake(settings))
    assert len(index_dirs(repo)) == 1


@pytest.mark.filterwarnings(r"ignore:optimize\(cleanup_older_than=0\):UserWarning")  # test-only retention
def test_crashed_partial_dir_swept_after_retention(repo: Path, monkeypatch) -> None:
    from datetime import timedelta

    from ken.store import db as store_db

    settings = load_settings(env={})
    add_folder(repo, settings, fake(settings))
    (ken_dir(repo) / "index-crashed-1").mkdir()
    add_folder(repo, settings, fake(settings))
    assert "index-crashed-1" in index_dirs(repo)  # too fresh to delete
    monkeypatch.setattr(store_db, "VERSION_RETENTION", timedelta(0))
    add_folder(repo, settings, fake(settings))
    assert index_dirs(repo) == ["index"]


# -- regressions from the P4b review -----------------------------------------------------------


def test_bad_vectors_become_ken_errors_and_flags_stay_honest(repo: Path, monkeypatch) -> None:
    settings = load_settings(env={})
    emb = fake(settings)
    original = emb.embed_documents
    monkeypatch.setattr(emb, "embed_documents", lambda texts: [[0.1, 0.2]] * len(texts))  # wrong dim
    index, report = add_folder(repo, settings, emb)
    assert report.pending > 0 and "run `ken reindex`" in (report.embedding_error or "")
    assert not index.meta.embedding_complete
    monkeypatch.setattr(emb, "embed_documents", lambda texts: original(texts)[:-1])  # one vector short
    _, report = add_folder(repo, settings, emb)
    assert report.pending > 0 and "vectors for" in (report.embedding_error or "")


def test_meta_marked_incomplete_before_first_flush(repo: Path, monkeypatch) -> None:
    settings = load_settings(env={})
    emb = fake(settings)
    add_folder(repo, settings, emb)
    (repo / "c.py").write_text("def gamma():\n    return 3\n", encoding="utf-8")
    original_add = Index.add_chunks

    def crash(self, chunks, vectors):
        original_add(self, chunks, vectors)
        raise RuntimeError("crash mid phase 1")

    monkeypatch.setattr(Index, "add_chunks", crash)
    with pytest.raises(RuntimeError):
        add_folder(repo, settings, emb)
    assert not Index.open(repo, settings).meta.embedding_complete


def test_reindex_outside_project_refuses(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(app, ["reindex"])
    assert result.exit_code != 0 and "ken add ." in result.exception.fix
    assert not (tmp_path / ".ken").exists()


def test_legacy_files_json_migrated(repo: Path) -> None:
    settings = load_settings(env={})
    add_folder(repo, settings, fake(settings))
    inner = ken_dir(repo) / "index" / "files.json"
    legacy = ken_dir(repo) / "files.json"
    inner.replace(legacy)
    _, report = add_folder(repo, settings, fake(settings))
    assert inner.is_file() and not legacy.exists()
    assert report.unchanged == 2 and not report.added
