"""Model-agnostic token estimates. Models are swappable, so no model-specific tokenizer is used."""

from __future__ import annotations

import math
from typing import Literal

TextKind = Literal["code", "prose"]

CHARS_PER_TOKEN: dict[str, float] = {"code": 3.5, "prose": 4.0}
SAFETY_MARGIN = 1.15
CHUNK_CAP_RATIO = 0.8


def estimate_tokens(text: str, kind: TextKind = "prose") -> int:
    """Conservative (over-)estimate of tokens in `text`."""
    if not text:
        return 0
    return math.ceil(len(text) / CHARS_PER_TOKEN[kind] * SAFETY_MARGIN)


def max_chars_for(tokens: int, kind: TextKind = "prose") -> int:
    """Largest text length whose estimate stays within `tokens`."""
    return max(0, math.floor(tokens * CHARS_PER_TOKEN[kind] / SAFETY_MARGIN))


def chunk_token_cap(configured_max: int, model_max_input: int) -> int:
    """Chunk size cap: min(configured, 80% of the embedder's input window)."""
    return max(1, min(configured_max, math.floor(model_max_input * CHUNK_CAP_RATIO)))
