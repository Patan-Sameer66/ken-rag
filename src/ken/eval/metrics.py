"""Retrieval metrics. A ranking is a list of (file, symbol-or-None) hits, best first."""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from dataclasses import dataclass

from ken.eval.dataset import Expected, Question

Hit = tuple[str, str | None]


def matches(hit: Hit, expected: Expected, *, symbol_level: bool) -> bool:
    file, symbol = hit
    if file != expected.file:
        return False
    if not symbol_level or expected.symbol is None:
        return True
    return symbol is not None and _symbol_matches(symbol, expected.symbol)


def first_hit_rank(ranking: Sequence[Hit], question: Question, *, symbol_level: bool) -> int | None:
    """1-based rank of the first result satisfying any expected entry, or None."""
    for rank, hit in enumerate(ranking, start=1):
        if any(matches(hit, e, symbol_level=symbol_level) for e in question.expected):
            return rank
    return None


@dataclass(frozen=True)
class Scores:
    recall_at_5: float
    recall_at_10: float
    mrr: float
    n: int


def score(ranks: Sequence[int | None]) -> Scores:
    n = len(ranks)
    if n == 0:
        return Scores(0.0, 0.0, 0.0, 0)
    return Scores(
        recall_at_5=sum(1 for r in ranks if r is not None and r <= 5) / n,
        recall_at_10=sum(1 for r in ranks if r is not None and r <= 10) / n,
        mrr=sum(1 / r for r in ranks if r is not None) / n,
        n=n,
    )


def median_ms(seconds: Sequence[float]) -> float:
    return round(statistics.median(seconds) * 1000, 1) if seconds else 0.0


def file_ranking(ranking: Sequence[Hit]) -> list[Hit]:
    """Collapse to unique files (first occurrence), for comparison with file-level baselines like grep."""
    seen: dict[str, None] = {}
    for file, _ in ranking:
        seen.setdefault(file, None)
    return [(file, None) for file in seen]


def _symbol_matches(found: str, wanted: str) -> bool:
    names = {part.strip() for part in found.replace(", ", ",").split(",")}
    leaves = {n.rpartition(".")[2] for n in names}
    return wanted in names or wanted in leaves or wanted.rpartition(".")[2] in leaves
