"""Live Ollama smoke tests. Auto-skipped when Ollama is down or the model is not pulled.

Override models with KEN_TEST_EMBED_MODEL / KEN_TEST_LLM_MODEL.
"""

from __future__ import annotations

import os
import time

import pytest

from ken.models.embedder import OllamaEmbedder
from ken.models.llm import GenOptions, Message, OllamaLLM
from ken.models.ollama import OllamaClient
from ken.models.profiles import get_profile

pytestmark = [pytest.mark.ollama, pytest.mark.integration]

HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
EMBED_MODEL = os.environ.get("KEN_TEST_EMBED_MODEL", "all-minilm")
LLM_MODEL = os.environ.get("KEN_TEST_LLM_MODEL", "qwen2.5:3b")


@pytest.fixture(scope="module")
def client() -> OllamaClient:
    host = HOST if HOST.startswith("http") else f"http://{HOST}"
    with OllamaClient(host, 120.0) as c:
        yield c


def _require(client: OllamaClient, model: str) -> None:
    names = set(client.list_models())
    if model not in names and f"{model}:latest" not in names:
        pytest.skip(f"model {model} not pulled (ollama pull {model})")


def test_embedder_live(client: OllamaClient) -> None:
    _require(client, EMBED_MODEL)
    emb = OllamaEmbedder(client, get_profile(EMBED_MODEL), batch_size=8, concurrency=2, keep_alive="1m")
    vectors = emb.embed_documents([f"def f{i}(): return {i}" for i in range(20)])
    assert len(vectors) == 20
    assert len({len(v) for v in vectors}) == 1 and emb.dim() == len(vectors[0])
    assert len(emb.embed_query("function that returns a number")) == emb.dim()


def test_llm_live(client: OllamaClient) -> None:
    _require(client, LLM_MODEL)
    llm = OllamaLLM(client, LLM_MODEL, configured_num_ctx=8192, min_num_ctx=8192, keep_alive="1m")
    info = llm.info()
    assert info.context_length > 0
    assert llm.num_ctx() >= 8192 or info.context_length < 8192
    start = time.perf_counter()
    text = "".join(llm.stream([Message("user", "Reply with exactly: ok")], GenOptions(max_tokens=8, temperature=0)))
    assert text.strip(), "no tokens streamed"
    assert time.perf_counter() - start < 120
