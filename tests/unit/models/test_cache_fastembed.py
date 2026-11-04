from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from fakes import FakeEmbedder
from ken.errors import KenError, ModelNotPulled
from ken.models.cache import CachedEmbedder, EmbeddingCache, text_key
from ken.models.fastembed_embedder import FastembedEmbedder, download_onnx_model
from ken.models.profiles import profile_hash
from ken.models.types import EmbedderProfile


def test_cache_roundtrip_and_isolation_by_profile(tmp_path: Path) -> None:
    with EmbeddingCache(tmp_path / "c.sqlite") as cache:
        cache.put_many("p1", {"k1": [0.5, -1.0], "k2": [2.0, 3.0]})
        assert cache.get_many("p1", ["k1", "k2", "k3"]) == {"k1": [0.5, -1.0], "k2": [2.0, 3.0]}
        assert cache.get_many("p2", ["k1"]) == {}
        assert cache.count("p1") == 2 and cache.count() == 2


def test_cache_persists_across_reopen(tmp_path: Path) -> None:
    path = tmp_path / "c.sqlite"
    with EmbeddingCache(path) as cache:
        cache.put_many("p", {"k": [1.0]})
    with EmbeddingCache(path) as cache:
        assert cache.get_many("p", ["k"]) == {"k": [1.0]}


def test_cache_handles_more_keys_than_sql_batch(tmp_path: Path) -> None:
    items = {f"k{i}": [float(i)] for i in range(1200)}
    with EmbeddingCache(tmp_path / "c.sqlite") as cache:
        cache.put_many("p", items)
        assert len(cache.get_many("p", list(items))) == 1200


def test_for_project_location(project: Path) -> None:
    with EmbeddingCache.for_project(project) as cache:
        assert cache.path == project / ".ken" / "cache" / "embeddings.sqlite"


def test_cached_embedder_only_embeds_misses(tmp_path: Path) -> None:
    inner = FakeEmbedder(dimension=8)
    with EmbeddingCache(tmp_path / "c.sqlite") as cache:
        emb = CachedEmbedder(inner, cache)
        first = emb.embed_documents(["a", "b"])
        assert inner.calls == [["a", "b"]]
        second = emb.embed_documents(["b", "c", "a"])
        assert inner.calls[-1] == ["c"]  # only the miss reached the model
        assert second[0] == pytest.approx(first[1], abs=1e-6) and second[2] == pytest.approx(first[0], abs=1e-6)
        assert (emb.hits, emb.misses) == (2, 3)
        assert emb.dim() == 8


def test_cached_embedder_dedupes_within_batch(tmp_path: Path) -> None:
    inner = FakeEmbedder()
    with EmbeddingCache(tmp_path / "c.sqlite") as cache:
        CachedEmbedder(inner, cache).embed_documents(["same", "same"])
    assert inner.calls == [["same"]]


def test_cache_keyed_by_profile_hash(tmp_path: Path) -> None:
    with EmbeddingCache(tmp_path / "c.sqlite") as cache:
        a = FakeEmbedder(profile=EmbedderProfile("model-a"))
        b = FakeEmbedder(profile=EmbedderProfile("model-b"))
        CachedEmbedder(a, cache).embed_documents(["t"])
        CachedEmbedder(b, cache).embed_documents(["t"])
        assert b.calls == [["t"]]  # different model -> no cross-model reuse
        assert cache.count(profile_hash(a.profile)) == 1
        assert list(cache.get_many(profile_hash(a.profile), [text_key("t")])) == [text_key("t")]


def test_queries_are_not_cached(tmp_path: Path) -> None:
    with EmbeddingCache(tmp_path / "c.sqlite") as cache:
        CachedEmbedder(FakeEmbedder(), cache).embed_query("private question")
        assert cache.count() == 0


class _FakeOnnxModel:
    def __init__(self) -> None:
        self.seen: list[list[str]] = []

    def embed(self, texts: list[str], batch_size: int) -> list[list[float]]:
        self.seen.append(texts)
        return [[float(len(t)), 1.0, 0.0] for t in texts]


def test_fastembed_applies_templates_and_offline_flag(tmp_path: Path) -> None:
    model = _FakeOnnxModel()
    calls: list[tuple[str, Path, bool]] = []

    def loader(name: str, cache_dir: Path, offline: bool) -> _FakeOnnxModel:
        calls.append((name, cache_dir, offline))
        return model

    profile = EmbedderProfile("BAAI/bge-small-en-v1.5", "q: {text}", "d: {text}")
    emb = FastembedEmbedder(profile, batch_size=4, cache_dir=tmp_path, loader=loader)
    emb.embed_query("x")
    emb.embed_documents(["y", "z"])
    assert model.seen == [["q: x"], ["d: y", "d: z"]]
    assert emb.dim() == 3
    assert calls == [("BAAI/bge-small-en-v1.5", tmp_path, True)]  # loaded once, offline


def test_fastembed_missing_local_model(tmp_path: Path) -> None:
    def loader(name: str, cache_dir: Path, offline: bool) -> None:
        raise ValueError("Could not find model locally")

    emb = FastembedEmbedder(EmbedderProfile("m"), batch_size=1, cache_dir=tmp_path, loader=loader)
    with pytest.raises(ModelNotPulled) as exc:
        emb.embed_query("x")
    assert "ken model pull --onnx m" in exc.value.fix


def test_fastembed_not_installed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setitem(sys.modules, "fastembed", None)
    emb = FastembedEmbedder(EmbedderProfile("m"), batch_size=1, cache_dir=tmp_path)
    with pytest.raises(KenError, match="optional `fastembed`") as exc:
        emb.embed_query("x")
    assert "ken-rag[onnx]" in exc.value.fix
    with pytest.raises(KenError, match="optional `fastembed`"):
        download_onnx_model("m", tmp_path)


def test_download_is_online(tmp_path: Path) -> None:
    calls: list[bool] = []
    download_onnx_model("m", tmp_path, loader=lambda n, d, offline: calls.append(offline))
    assert calls == [False]


def test_offline_env_restored(monkeypatch: pytest.MonkeyPatch) -> None:
    from ken.models.fastembed_embedder import _offline_env

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")
    with _offline_env():
        assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert "HF_HUB_OFFLINE" not in os.environ
    assert os.environ["TRANSFORMERS_OFFLINE"] == "0"
