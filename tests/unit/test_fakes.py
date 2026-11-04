from __future__ import annotations

import math

from fakes import FakeEmbedder, FakeLLM
from ken.models.types import EmbedderProfile


def test_fake_embedder_deterministic_unit_vectors() -> None:
    emb = FakeEmbedder(dimension=24)
    a, b = emb.embed_documents(["hello", "hello"])
    assert a == b
    assert len(a) == 24 == emb.dim()
    assert math.isclose(sum(v * v for v in a), 1.0, rel_tol=1e-9)
    assert emb.embed_documents(["other"])[0] != a


def test_fake_embedder_applies_profile_templates() -> None:
    emb = FakeEmbedder(profile=EmbedderProfile("p", query_template="q: {text}", doc_template="d: {text}"))
    emb.embed_query("x")
    emb.embed_documents(["y"])
    assert emb.calls == [["q: x"], ["d: y"]]
    assert emb.embed_query("x") != emb.embed_documents(["x"])[0]


def test_fake_llm_scripts() -> None:
    llm = FakeLLM(token_scripts=[["a", "b"]], tool_turns=["turn1"])
    assert list(llm.stream([{"role": "user", "content": "hi"}])) == ["a", "b"]
    assert list(llm.stream([])) == []
    assert llm.chat_with_tools([], tools=[]) == "turn1"
    assert llm.info().supports_tools
