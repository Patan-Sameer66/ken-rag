"""LLM backend protocol + Ollama implementation (streaming chat and tool calls)."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from ken.config import Settings
from ken.errors import KenError, OllamaRequestFailed
from ken.models.ollama import OllamaClient
from ken.models.types import HardwareInfo, ModelInfo

Role = Literal["system", "user", "assistant", "tool"]


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: Mapping[str, Any]


@dataclass(frozen=True)
class Message:
    role: Role
    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    tool_name: str | None = None


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: Mapping[str, Any]  # JSON schema


@dataclass(frozen=True)
class ToolTurn:
    content: str
    tool_calls: tuple[ToolCall, ...]


@dataclass(frozen=True)
class GenOptions:
    temperature: float = 0.2
    max_tokens: int | None = None
    num_ctx: int | None = None  # explicit override; normally derived from the model


class LLMBackend(Protocol):
    def info(self) -> ModelInfo: ...

    def num_ctx(self) -> int: ...

    def stream(self, messages: Sequence[Message], options: GenOptions | None = None) -> Iterator[str]: ...

    def chat_with_tools(
        self, messages: Sequence[Message], tools: Sequence[ToolSpec], options: GenOptions | None = None
    ) -> ToolTurn: ...


def resolve_num_ctx(model_context: int, configured: int, floor: int) -> int:
    """min(model max, configured), raised to `floor` ([llm].min_num_ctx) when the model supports it."""
    if model_context <= 0:
        return max(configured, floor)
    value = min(model_context, configured)
    if value < floor <= model_context:
        value = floor
    return value


class OllamaLLM:
    def __init__(
        self,
        client: OllamaClient,
        model: str,
        *,
        configured_num_ctx: int,
        min_num_ctx: int,
        keep_alive: str,
        owns_client: bool = False,
    ) -> None:
        self.model = model
        self._client = client
        self._configured_num_ctx = configured_num_ctx
        self._min_num_ctx = min_num_ctx
        self._keep_alive = keep_alive
        self._owns_client = owns_client
        self._info: ModelInfo | None = None

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> OllamaLLM:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def info(self) -> ModelInfo:
        if self._info is None:
            data = self._client.post("/api/show", {"model": self.model}, model=self.model)
            self._info = parse_show(self.model, data)
        return self._info

    def num_ctx(self) -> int:
        return resolve_num_ctx(self.info().context_length, self._configured_num_ctx, self._min_num_ctx)

    def stream(self, messages: Sequence[Message], options: GenOptions | None = None) -> Iterator[str]:
        payload = self._payload(messages, options or GenOptions(), stream=True)
        for event in self._client.stream("/api/chat", payload, model=self.model):
            message = event.get("message")
            piece = message.get("content", "") if isinstance(message, dict) else ""
            if piece:
                yield piece
            if event.get("done"):
                return
        raise OllamaRequestFailed(f"Ollama stream ended before completion ({self.model})")

    def chat_with_tools(
        self, messages: Sequence[Message], tools: Sequence[ToolSpec], options: GenOptions | None = None
    ) -> ToolTurn:
        if not self.info().supports_tools:
            raise KenError(
                f"Model '{self.model}' does not support tool calling.",
                "Use `ken ask --one-shot`, or switch with `ken model use <model>`.",
            )
        payload = self._payload(messages, options or GenOptions(), stream=False)
        payload["tools"] = [_tool_json(t) for t in tools]
        message = self._client.post("/api/chat", payload, model=self.model).get("message")
        if not isinstance(message, dict):
            raise OllamaRequestFailed(f"Ollama chat response had no message ({self.model})")
        raw_calls = message.get("tool_calls") or ()
        calls = tuple(_parse_tool_call(c) for c in raw_calls if isinstance(c, dict))
        return ToolTurn(content=str(message.get("content") or ""), tool_calls=calls)

    def _payload(self, messages: Sequence[Message], options: GenOptions, *, stream: bool) -> dict[str, Any]:
        opts: dict[str, Any] = {"num_ctx": options.num_ctx or self.num_ctx(), "temperature": options.temperature}
        if options.max_tokens is not None:
            opts["num_predict"] = options.max_tokens
        return {
            "model": self.model,
            "messages": [_message_json(m) for m in messages],
            "stream": stream,
            "options": opts,
            "keep_alive": self._keep_alive,
        }


def parse_show(model: str, data: Mapping[str, Any]) -> ModelInfo:
    model_info = data.get("model_info") or {}
    context = next((int(v) for k, v in model_info.items() if k.endswith(".context_length")), 0)
    capabilities = data.get("capabilities")
    # Older Ollama has no `capabilities`: infer tool support from the chat template.
    tools = "tools" in capabilities if isinstance(capabilities, list) else ".Tools" in str(data.get("template", ""))
    return ModelInfo(name=model, context_length=context, supports_tools=tools)


def create_llm(
    settings: Settings, client: OllamaClient | None = None, hardware: HardwareInfo | None = None
) -> OllamaLLM:
    from ken.setup.hardware import resolve_llm_model

    return OllamaLLM(
        client or OllamaClient.from_settings(settings.ollama),
        resolve_llm_model(settings, hardware),
        configured_num_ctx=settings.llm.num_ctx,
        min_num_ctx=settings.llm.min_num_ctx,
        keep_alive=settings.ollama.keep_alive,
        owns_client=client is None,
    )


def _message_json(message: Message) -> dict[str, Any]:
    out: dict[str, Any] = {"role": message.role, "content": message.content}
    if message.tool_calls:
        out["tool_calls"] = [{"function": {"name": c.name, "arguments": dict(c.arguments)}} for c in message.tool_calls]
    if message.tool_name:
        out["tool_name"] = message.tool_name
    return out


def _tool_json(tool: ToolSpec) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {"name": tool.name, "description": tool.description, "parameters": dict(tool.parameters)},
    }


def _parse_tool_call(raw: Mapping[str, Any]) -> ToolCall:
    function = raw.get("function")
    if not isinstance(function, dict):
        return ToolCall(name="", arguments={"_raw": raw})
    arguments: Any = function.get("arguments", {})
    if isinstance(arguments, str):  # some models return JSON-encoded arguments
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError:
            arguments = {"_raw": arguments}
    if not isinstance(arguments, dict):
        arguments = {"_raw": arguments}
    return ToolCall(name=str(function.get("name", "")), arguments=arguments)
