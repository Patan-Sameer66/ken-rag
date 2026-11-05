"""Line-window chunking: the fallback for unsupported languages / parse failures, and the 'window' strategy."""

from __future__ import annotations

from collections.abc import Sequence

from ken.chunk.types import Span
from ken.models.tokens import TextKind, estimate_tokens, max_chars_for

DEFAULT_OVERLAP = 0.12


def window_spans(
    lines: Sequence[str],
    cap_tokens: int,
    *,
    first_line: int = 1,
    is_fallback: bool,
    kind: TextKind = "code",
    overlap: float = DEFAULT_OVERLAP,
) -> list[Span]:
    """Greedy windows of whole lines under `cap_tokens`, overlapping by ~`overlap` of each window."""
    spans: list[Span] = []
    start, total = 0, len(lines)
    while start < total:
        end = _window_end(lines, start, cap_tokens, kind)
        span = _span(lines, start, end, cap_tokens, first_line, is_fallback, kind)
        if span is not None:
            spans.append(span)
        if end >= total:
            break
        back = int((end - start) * overlap) if end - start > 1 else 0
        start = max(start + 1, end - back)
    return spans


def _window_end(lines: Sequence[str], start: int, cap: int, kind: TextKind) -> int:
    end, used = start, 0
    while end < len(lines):
        cost = estimate_tokens(lines[end] + "\n", kind)
        if end > start and used + cost > cap:
            break
        used += cost
        end += 1
    return end


def _span(
    lines: Sequence[str], start: int, end: int, cap: int, first_line: int, is_fallback: bool, kind: TextKind
) -> Span | None:
    while start < end and not lines[start].strip():
        start += 1
    while end > start and not lines[end - 1].strip():
        end -= 1
    if start >= end:
        return None
    text = "\n".join(lines[start:end])
    if end - start == 1:  # a single line longer than the cap (e.g. a giant literal): hard cut
        text = text[: max(1, max_chars_for(cap, kind))]
    return Span(text=text, line_start=first_line + start, line_end=first_line + end - 1, is_fallback=is_fallback)
