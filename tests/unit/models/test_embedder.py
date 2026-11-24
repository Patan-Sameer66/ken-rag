from __future__ import annotations

import json
import threading

import httpx
import pytest

from ken.config import load_settings
from ken.errors import ModelNotPulled, OllamaRequestFailed
from ken.models.embedder import Embedder, OllamaEmbedder, create_embedder
from ken.models.ollama import OllamaClient
from ken.models.profiles import get_profile

DIM = 8


class FakeOllama:
    """MockTransport handler for /api/embed: vector[0] encodes the input index in the request."""

    def __init__(self, dim: int = DIM, drop_one: bool = False) -> None:
        self.dim = dim
        self.drop_one = drop_one
        self.requests: list[dict] = []
        self._lock = threading.Lock()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        with self._lock:
            self.requests.append(body)
        inputs = body["input"]
        vectors = [[float(len(text))] + [0.5] * (self.dim - 1) for text in inputs]
        if self.drop_one:
            vectors = vectors[:-1]
        return httpx.Response(200, json={"embeddings": vectors})


def make(fake: FakeOllama, model: str = "nomic-embed-text", batch: int = 4, conc: int = 1) -> OllamaEmbedder:
    client = OllamaClient("http://o.test", 5, transport=httpx.MockTransport(fake), sleep=lambda _: None)
    return OllamaEmbedder(client, get_profile(model), batch_size=batch, concurrency=conc, keep_alive="5m")


def test_batches_and_preserves_order_under_concurrency() -> None:
    fake = FakeOllama()
    emb = make(fake, batch=4, conc=3)
    texts = ["x" * i for i in range(1, 11)]  # lengths 1..10
    vectors = emb.embed_documents(texts)
    assert sorted(len(r["input"]) for r in fake.requests) == [2, 4, 4]
    prefix = len("search_document: ")
    assert [int(v[0]) - prefix for v in vectors] == list(range(1, 11))


def test_payload_has_model_keep_alive_truncate() -> None:
    fake = FakeOllama()
    make(fake).embed_documents(["a"])
    assert fake.requests[0] == {
        "model": "nomic-embed-text",
        "input": ["search_document: a"],
        "keep_alive": "5m",
        "truncate": True,
    }


def test_query_uses_query_template() -> None:
    fake = FakeOllama()
    make(fake).embed_query("where is auth")
    assert fake.requests[0]["input"] == ["search_query: where is auth"]


def test_generic_profile_sends_raw_text() -> None:
    fake = FakeOllama()
    make(fake, model="some-new-embedder").embed_query("q")
    assert fake.requests[0]["input"] == ["q"]


def test_dim_probe_once_then_cached() -> None:
    fake = FakeOllama(dim=12)
    emb = make(fake)
    assert emb.dim() == 12
    assert emb.dim() == 12
    assert len(fake.requests) == 1


def test_dim_learned_from_documents_without_probe() -> None:
    fake = FakeOllama(dim=6)
    emb = make(fake)
    emb.embed_documents(["a", "b"])
    assert emb.dim() == 6
    assert len(fake.requests) == 1


def test_empty_input_makes_no_call() -> None:
    fake = FakeOllama()
    assert make(fake).embed_documents([]) == []
    assert fake.requests == []


def test_count_mismatch_raises() -> None:
    with pytest.raises(OllamaRequestFailed, match="embeddings for 1 inputs"):  # still fails after splitting
        make(FakeOllama(drop_one=True)).embed_documents(["a", "b"])


class Overloaded(FakeOllama):
    """A slow server: batches larger than `limit` fail (5xx, like a timeout after retries)."""

    def __init__(self, limit: int) -> None:
        super().__init__()
        self.limit = limit

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if len(json.loads(request.content)["input"]) > self.limit:
            with self._lock:
                self.requests.append(json.loads(request.content))
            return httpx.Response(503, json={"error": "busy"})
        return super().__call__(request)


def test_failed_batch_is_split_and_order_kept() -> None:
    fake = Overloaded(limit=2)
    texts = ["a" * n for n in range(1, 9)]
    vectors = make(fake, model="unknown-model", batch=8).embed_documents(texts)
    assert [v[0] for v in vectors] == [float(n) for n in range(1, 9)]
    assert max(len(r["input"]) for r in fake.requests if r is not None) == 8  # the first, failed attempt


def test_single_text_that_fails_still_raises() -> None:
    with pytest.raises(OllamaRequestFailed):
        make(Overloaded(limit=0), batch=4).embed_documents(["a", "b"])


def test_dim_change_raises() -> None:
    fake = FakeOllama(dim=4)
    emb = make(fake)
    emb.embed_query("a")
    fake.dim = 5
    with pytest.raises(OllamaRequestFailed, match="changed from 4 to 5"):
        emb.embed_query("b")


def test_invalid_embedding_is_not_split_and_retried() -> None:
    class EmptyVectors(FakeOllama):
        def __call__(self, request: httpx.Request) -> httpx.Response:
            with self._lock:
                self.requests.append(json.loads(request.content))
            return httpx.Response(200, json={"embeddings": [[] for _ in json.loads(request.content)["input"]]})

    fake = EmptyVectors()
    with pytest.raises(OllamaRequestFailed, match="empty embedding"):
        make(fake, batch=8).embed_documents(["a"] * 8)
    assert len(fake.requests) == 1  # no 8 -> 4+4 -> ... cascade


def test_missing_model() -> None:
    client = OllamaClient(
        "http://o.test",
        5,
        transport=httpx.MockTransport(lambda _: httpx.Response(404, json={"error": "model not found"})),
    )
    emb = OllamaEmbedder(client, get_profile("nomic-embed-text"), batch_size=8, concurrency=1, keep_alive="1m")
    with pytest.raises(ModelNotPulled, match="nomic-embed-text"):
        emb.embed_query("x")


def test_factory_uses_settings_and_profile_overrides(project) -> None:
    (project / ".ken" / "config.toml").write_text(
        '[embed]\nmodel = "custom:1b"\nbatch_size = 2\n[embedders."custom"]\nquery_template = "Q> {text}"\n',
        encoding="utf-8",
    )
    fake = FakeOllama()
    client = OllamaClient("http://o.test", 5, transport=httpx.MockTransport(fake))
    emb = create_embedder(load_settings(project, env={}), client=client)
    assert isinstance(emb, Embedder)
    emb.embed_query("hi")
    emb.embed_documents(["a", "b", "c"])
    assert fake.requests[0] == {"model": "custom:1b", "input": ["Q> hi"], "keep_alive": "10m", "truncate": True}
    assert [len(r["input"]) for r in fake.requests[1:]] == [2, 1]


def test_malformed_embedding_values() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"embeddings": [["x", None]]})

    client = OllamaClient("http://o.test", 5, transport=httpx.MockTransport(handler))
    emb = OllamaEmbedder(client, get_profile("m"), batch_size=1, concurrency=1, keep_alive="1m")
    with pytest.raises(OllamaRequestFailed, match="malformed embedding"):
        emb.embed_query("q")


def test_factory_owns_client_only_when_it_created_it(project) -> None:
    settings = load_settings(project, env={})
    shared = OllamaClient("http://o.test", 5, transport=httpx.MockTransport(FakeOllama()))
    with create_embedder(settings, client=shared):
        pass
    assert not shared._http.is_closed  # caller's client untouched
    owned = create_embedder(settings)
    owned.close()
    assert owned._client._http.is_closed
