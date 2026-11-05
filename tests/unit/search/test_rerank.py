from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from fakes import FakeEmbedder
from ken.config import load_settings
from ken.errors import KenError, ModelNotPulled
from ken.models.profiles import get_profile
from ken.search.hybrid import search
from ken.search.rerank import FastembedReranker, rerank_order
from ken.store.indexer import add_folder


class KeywordScorer:
    """Fake cross-encoder: documents mentioning the needle score highest."""

    def __init__(self, needle: str) -> None:
        self.needle = needle
        self.calls: list[int] = []

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        self.calls.append(len(documents))
        return [1.0 if self.needle in d else 0.0 for d in documents]


class Broken:
    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        raise ModelNotPulled("BAAI/bge-reranker-base", fix="Run `ken model pull --onnx BAAI/bge-reranker-base`.")


@pytest.fixture
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    for i in range(6):
        (tmp_path / f"mod{i}.py").write_text(
            f"def retry_{i}(fn):\n    '''Retry the request.'''\n    return fn()  # marker{i}\n", encoding="utf-8"
        )
    settings = load_settings(env={})
    embedder = FakeEmbedder(profile=get_profile(settings.embed.model))
    index, _ = add_folder(tmp_path, settings, embedder)
    return index, embedder, settings


def test_rerank_reorders_with_fake_scorer(setup) -> None:
    index, embedder, settings = setup
    base = search(index, embedder, "retry the request", k=6, config=settings.search)
    last = base.results[-1].rel_path
    scorer = KeywordScorer(last)
    reranked = search(index, embedder, "retry the request", k=6, rerank=True, reranker=scorer, explain=True)
    assert reranked.results[0].rel_path == last
    assert scorer.calls and scorer.calls[0] <= 30
    assert any(b.startswith("rerank") for b in reranked.results[0].explain.boosts)


def test_rerank_off_by_default(setup) -> None:
    index, embedder, settings = setup
    scorer = KeywordScorer("x")
    search(index, embedder, "retry", config=settings.search, reranker=scorer)
    assert scorer.calls == []


def test_rerank_failure_keeps_fused_order(setup) -> None:
    index, embedder, settings = setup
    base = search(index, embedder, "retry the request", k=4, config=settings.search)
    out = search(index, embedder, "retry the request", k=4, rerank=True, reranker=Broken(), config=settings.search)
    assert [r.rel_path for r in out.results] == [r.rel_path for r in base.results]
    assert any("Reranking unavailable" in n for n in out.notes)


def test_rerank_order_ties_keep_original() -> None:
    assert rerank_order("q", ["a", "b", "c"], KeywordScorer("zzz")) == [(0, 0.0), (1, 0.0), (2, 0.0)]


def test_fastembed_reranker_errors_are_ken_errors(tmp_path: Path) -> None:
    def missing(name, cache, offline):
        raise OSError("not found locally")

    with pytest.raises(ModelNotPulled, match="ken model pull --onnx"):
        FastembedReranker("m", cache_dir=tmp_path, loader=missing).score("q", ["d"])

    class Encoder:
        def rerank(self, query, docs):
            return [0.5]

    reranker = FastembedReranker("m", cache_dir=tmp_path, loader=lambda n, c, o: Encoder())
    assert reranker.score("q", ["d"]) == [0.5]
    with pytest.raises(KenError, match="2 documents"):
        reranker.score("q", ["d", "e"])


def test_rerank_scores_stay_above_fused_scale_and_flag_set(setup) -> None:
    index, embedder, _ = setup

    class Negative:
        def score(self, query, documents):
            return [-5.0 - i for i in range(len(documents))]

    out = search(index, embedder, "retry the request", k=6, rerank=True, reranker=Negative())
    assert out.reranked and all(1.0 < r.score < 2.0 for r in out.results)
    assert not search(index, embedder, "retry", rerank=True, reranker=Broken()).reranked


def test_failed_reranker_load_is_cached(tmp_path: Path) -> None:
    calls = []

    def missing(name, cache, offline):
        calls.append(name)
        raise OSError("not found locally")

    reranker = FastembedReranker("m", cache_dir=tmp_path, loader=missing)
    for _ in range(3):
        with pytest.raises(ModelNotPulled):
            reranker.score("q", ["d"])
    assert calls == ["m"]
