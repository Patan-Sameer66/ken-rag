"""Model-layer value types shared across phases (logic lives in P1 modules)."""

from __future__ import annotations

from dataclasses import dataclass

GENERIC_TEMPLATE = "{text}"


@dataclass(frozen=True)
class EmbedderProfile:
    name: str
    query_template: str = GENERIC_TEMPLATE
    doc_template: str = GENERIC_TEMPLATE
    max_input_tokens: int = 2048


@dataclass(frozen=True)
class Tier:
    name: str
    min_score: float
    llm: str


@dataclass(frozen=True)
class ModelInfo:
    name: str
    context_length: int
    supports_tools: bool


@dataclass(frozen=True)
class HardwareInfo:
    ram_gb: float
    vram_gb: float | None
    apple_silicon: bool
