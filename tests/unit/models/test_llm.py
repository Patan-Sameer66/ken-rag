from __future__ import annotations

import json

import httpx
import pytest

from ken.config import load_settings
from ken.errors import KenError
from ken.models.llm import (
    GenOptions,
    Message,
    OllamaLLM,
    ToolCall,
    ToolSpec,
    create_llm,
    parse_show,
    resolve_num_ctx,
)
from ken.models.ollama import OllamaClient
from ken.models.types import HardwareInfo

SHOW = {"model_info": {"general.architecture": "qwen2", "qwen2.context_length": 32768}, "capabilities": ["tools"]}


class FakeChat:
    def __init__(self, show: dict = SHOW, chat_body: bytes | dict | None = None) -> None:
        self.show = show
        self.chat_body = chat_body
        self.requests: list[tuple[str, dict]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append((request.url.path, body))
        if request.url.path == "/api/show":
            return httpx.Response(200, json=self.show)
        if isinstance(self.chat_body, bytes):
            return httpx.Response(200, content=self.chat_body)
        return httpx.Response(200, json=self.chat_body or {})

    def chats(self) -> list[dict]:
        return [b for p, b in self.requests if p == "/api/chat"]


def make(fake: FakeChat, configured: int = 16384) -> OllamaLLM:
    client = OllamaClient("http://o.test", 5, transport=httpx.MockTransport(fake), sleep=lambda _: None)
    return OllamaLLM(client, "qwen2.5:3b", configured_num_ctx=configured, min_num_ctx=8192, keep_alive="5m")


@pytest.mark.parametrize(
    ("model_ctx", "configured", "expected"),
    [
        (32768, 16384, 16384),  # configured below model max
        (4096, 16384, 4096),  # model is the limit
        (32768, 2048, 8192),  # floor applies when model supports it
        (0, 8192, 8192),  # unknown model context
        (0, 2048, 8192),
    ],
)
def test_resolve_num_ctx(model_ctx: int, configured: int, expected: int) -> None:
    assert resolve_num_ctx(model_ctx, configured, 8192) == expected


def test_parse_show_capabilities_and_template_fallback() -> None:
    assert parse_show("m", SHOW).context_length == 32768
    assert parse_show("m", SHOW).supports_tools
    old = {"model_info": {"llama.context_length": 8192}, "template": "{{ if .Tools }}...{{ end }}"}
    assert parse_show("m", old).supports_tools
    assert not parse_show("m", {"capabilities": ["completion"]}).supports_tools
    assert parse_show("m", {}).context_length == 0


def test_stream_payload_and_tokens() -> None:
    lines = [{"message": {"content": "Hel"}}, {"message": {"content": "lo"}}, {"done": True}]
    fake = FakeChat(chat_body="\n".join(json.dumps(x) for x in lines).encode())
    llm = make(fake)
    out = list(llm.stream([Message("system", "s"), Message("user", "hi")], GenOptions(max_tokens=50)))
    assert out == ["Hel", "lo"]
    body = fake.chats()[0]
    assert body["stream"] is True and body["keep_alive"] == "5m"
    assert body["options"] == {"num_ctx": 16384, "temperature": 0.2, "num_predict": 50}
    assert body["messages"] == [{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}]


def test_info_fetched_once() -> None:
    fake = FakeChat(chat_body=b'{"done": true}')
    llm = make(fake)
    list(llm.stream([Message("user", "a")]))
    list(llm.stream([Message("user", "b")]))
    assert [p for p, _ in fake.requests].count("/api/show") == 1


def test_chat_with_tools_parses_calls() -> None:
    reply = {
        "message": {
            "content": "",
            "tool_calls": [
                {"function": {"name": "search", "arguments": {"query": "auth"}}},
                {"function": {"name": "read_lines", "arguments": '{"path": "a.py", "start": 1}'}},
            ],
        }
    }
    fake = FakeChat(chat_body=reply)
    tool = ToolSpec("search", "Search code", {"type": "object", "properties": {"query": {"type": "string"}}})
    turn = make(fake).chat_with_tools([Message("user", "q")], [tool])
    assert turn.tool_calls == (
        ToolCall("search", {"query": "auth"}),
        ToolCall("read_lines", {"path": "a.py", "start": 1}),
    )
    sent = fake.chats()[0]
    assert sent["stream"] is False
    assert sent["tools"][0]["function"]["name"] == "search"


def test_tool_messages_serialised() -> None:
    fake = FakeChat(chat_body={"message": {"content": "done"}})
    history = [
        Message("user", "q"),
        Message("assistant", "", tool_calls=(ToolCall("search", {"query": "x"}),)),
        Message("tool", "results...", tool_name="search"),
    ]
    assert make(fake).chat_with_tools(history, []).content == "done"
    msgs = fake.chats()[0]["messages"]
    assert msgs[1]["tool_calls"] == [{"function": {"name": "search", "arguments": {"query": "x"}}}]
    assert msgs[2] == {"role": "tool", "content": "results...", "tool_name": "search"}


def test_tools_unsupported_raises() -> None:
    fake = FakeChat(show={"capabilities": ["completion"]})
    with pytest.raises(KenError, match="does not support tool calling") as exc:
        make(fake).chat_with_tools([Message("user", "q")], [])
    assert "--one-shot" in exc.value.fix


def test_create_llm_uses_configured_or_tier_model(project) -> None:
    settings = load_settings(project, env={})
    client = OllamaClient("http://o.test", 5, transport=httpx.MockTransport(FakeChat()))
    big = HardwareInfo(ram_gb=32, vram_gb=None, apple_silicon=False)
    small = HardwareInfo(ram_gb=4, vram_gb=None, apple_silicon=False)
    assert create_llm(settings, client, hardware=big).model == "qwen3:8b"
    assert create_llm(settings, client, hardware=small).model == "qwen2.5:1.5b"
    (project / ".ken" / "config.toml").write_text('[llm]\nmodel = "mistral:7b"\n', encoding="utf-8")
    assert create_llm(load_settings(project, env={}), client, hardware=small).model == "mistral:7b"


def test_truncated_stream_raises() -> None:
    from ken.errors import OllamaRequestFailed

    fake = FakeChat(chat_body=json.dumps({"message": {"content": "partial"}}).encode())
    with pytest.raises(OllamaRequestFailed, match="ended before completion"):
        list(make(fake).stream([Message("user", "q")]))


def test_malformed_tool_calls_are_guarded() -> None:
    reply = {
        "message": {
            "content": None,
            "tool_calls": [
                {"function": None},
                {"function": {"name": "a", "arguments": "[1, 2]"}},
                {"function": {"name": "b", "arguments": "{not json"}},
                "garbage",
            ],
        }
    }
    turn = make(FakeChat(chat_body=reply)).chat_with_tools([Message("user", "q")], [])
    assert turn.content == ""
    assert [c.name for c in turn.tool_calls] == ["", "a", "b"]
    assert turn.tool_calls[1].arguments == {"_raw": [1, 2]}
    assert turn.tool_calls[2].arguments == {"_raw": "{not json"}


def test_chat_without_message_raises() -> None:
    from ken.errors import OllamaRequestFailed

    with pytest.raises(OllamaRequestFailed, match="no message"):
        make(FakeChat(chat_body={"done": True})).chat_with_tools([Message("user", "q")], [])


def test_min_num_ctx_comes_from_settings(project) -> None:
    (project / ".ken" / "config.toml").write_text("[llm]\nnum_ctx = 2048\nmin_num_ctx = 4096\n", encoding="utf-8")
    client = OllamaClient("http://o.test", 5, transport=httpx.MockTransport(FakeChat()))
    llm = create_llm(load_settings(project, env={}), client, hardware=HardwareInfo(8, None, False))
    assert llm.num_ctx() == 4096
