"""Deterministic stand-ins for Ollama so unit tests never need a model or network."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

from ken.models.types import EmbedderProfile, ModelInfo


@dataclass
class FakeEmbedder:
    """Hash-based embedder: same text -> same unit vector. Applies profile templates like the real one."""

    profile: EmbedderProfile = field(default_factory=lambda: EmbedderProfile(name="fake-embed"))
    dimension: int = 16
    calls: list[list[str]] = field(default_factory=list)

    def dim(self) -> int:
        return self.dimension

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        rendered = [self.profile.doc_template.format(text=t) for t in texts]
        self.calls.append(rendered)
        return [self._vector(t) for t in rendered]

    def embed_query(self, text: str) -> list[float]:
        rendered = self.profile.query_template.format(text=text)
        self.calls.append([rendered])
        return self._vector(rendered)

    def _vector(self, text: str) -> list[float]:
        raw: list[float] = []
        counter = 0
        while len(raw) < self.dimension:
            digest = hashlib.sha256(f"{counter}:{text}".encode()).digest()
            raw.extend((b - 127.5) / 127.5 for b in digest)
            counter += 1
        values = raw[: self.dimension]
        norm = math.sqrt(sum(v * v for v in values)) or 1.0
        return [v / norm for v in values]


@dataclass
class FakeLLM:
    """Scripted LLM: `stream` yields the next scripted token list; tool turns are popped in order."""

    token_scripts: list[list[str]] = field(default_factory=list)
    tool_turns: list[object] = field(default_factory=list)
    model_info: ModelInfo = field(
        default_factory=lambda: ModelInfo(name="fake-llm", context_length=8192, supports_tools=True)
    )
    received: list[Sequence[object]] = field(default_factory=list)

    def info(self) -> ModelInfo:
        return self.model_info

    def num_ctx(self) -> int:
        return self.model_info.context_length

    def stream(self, messages: Sequence[object], options: object = None) -> Iterator[str]:
        self.received.append(messages)
        tokens = self.token_scripts.pop(0) if self.token_scripts else []
        yield from tokens

    def chat_with_tools(self, messages: Sequence[object], tools: object, options: object = None) -> object:
        self.received.append(messages)
        if not self.tool_turns:
            raise AssertionError("FakeLLM ran out of scripted tool turns")
        return self.tool_turns.pop(0)
