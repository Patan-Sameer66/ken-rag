from __future__ import annotations

import json
from collections.abc import Callable

import httpx
import pytest

from ken.errors import KenError, ModelNotPulled, OllamaNotRunning, OllamaRequestFailed
from ken.models.ollama import OllamaClient

Handler = Callable[[httpx.Request], httpx.Response]


def make_client(handler: Handler, retries: int = 3) -> tuple[OllamaClient, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    client = OllamaClient(
        "http://ollama.test", 5.0, transport=httpx.MockTransport(wrapped), retries=retries, sleep=lambda _: None
    )
    return client, seen


def test_version_and_models() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.12.0"})
        return httpx.Response(200, json={"models": [{"name": "a:latest"}, {"name": "b"}]})

    client, _ = make_client(handler)
    assert client.version() == "0.12.0"
    assert client.is_running()
    assert client.list_models() == ("a:latest", "b")


def test_retries_5xx_then_succeeds() -> None:
    responses = iter([httpx.Response(500, json={"error": "busy"}), httpx.Response(200, json={"ok": 1})])
    client, seen = make_client(lambda _: next(responses))
    assert client.post("/api/embed", {"model": "m"}) == {"ok": 1}
    assert len(seen) == 2


def test_gives_up_after_retries() -> None:
    client, seen = make_client(lambda _: httpx.Response(503, json={"error": "overloaded"}), retries=3)
    with pytest.raises(OllamaRequestFailed, match=r"after 3 attempts.*overloaded"):
        client.post("/api/embed", {})
    assert len(seen) == 3


def test_timeout_is_retried() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ReadTimeout("slow", request=request)
        return httpx.Response(200, json={"ok": True})

    client, _ = make_client(handler)
    assert client.post("/api/embed", {}) == {"ok": True}


def test_connect_error_is_not_running_without_retry() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    client, seen = make_client(handler)
    with pytest.raises(OllamaNotRunning, match=r"ollama\.test") as exc:
        client.post("/api/embed", {})
    assert "ollama serve" in exc.value.fix
    assert len(seen) == 1
    assert client.is_running() is False


def test_missing_model_maps_to_model_not_pulled() -> None:
    client, _ = make_client(
        lambda _: httpx.Response(404, json={"error": 'model "nomic-embed-text" not found, try pulling it first'})
    )
    with pytest.raises(ModelNotPulled) as exc:
        client.post("/api/embed", {"model": "nomic-embed-text"}, model="nomic-embed-text")
    assert exc.value.fix == "Run `ollama pull nomic-embed-text`."


def test_other_4xx_is_plain_error_no_retry() -> None:
    client, seen = make_client(lambda _: httpx.Response(400, json={"error": "bad input"}))
    with pytest.raises(KenError, match="bad input"):
        client.post("/api/embed", {})
    assert len(seen) == 1


def test_stream_ndjson() -> None:
    body = "\n".join(json.dumps(e) for e in [{"message": {"content": "he"}}, {"message": {"content": "y"}}, {}])
    client, _ = make_client(lambda _: httpx.Response(200, content=body.encode()))
    events = list(client.stream("/api/chat", {"model": "m"}))
    assert [e.get("message", {}).get("content") for e in events] == ["he", "y", None]


def test_stream_error_event_raises() -> None:
    body = json.dumps({"message": {"content": "a"}}) + "\n" + json.dumps({"error": "oom"})
    client, _ = make_client(lambda _: httpx.Response(200, content=body.encode()))
    with pytest.raises(OllamaRequestFailed, match="oom"):
        list(client.stream("/api/chat", {}))


def test_stream_missing_model() -> None:
    client, _ = make_client(lambda _: httpx.Response(404, json={"error": "model 'x' not found"}))
    with pytest.raises(ModelNotPulled):
        list(client.stream("/api/chat", {}, model="x"))
