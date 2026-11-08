"""Keyword baseline: what an agent gets from grepping the question's words. File-level ranking."""

from __future__ import annotations

import re
import subprocess
from collections import Counter
from pathlib import Path

from ken.config import Settings
from ken.ingest.walker import walk
from ken.sysexec import find_executable

STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from", "get", "how",
        "i", "in", "is", "it", "of", "on", "or", "the", "to", "what", "when", "where", "which", "who", "why",
        "with", "this", "that", "these", "those", "handled", "code", "function", "method", "class", "file",
        "there", "into",
    }
)  # fmt: skip
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
RG_TIMEOUT_S = 30


def keywords(question: str) -> list[str]:
    words = [w for w in _WORD.findall(question) if w.lower() not in STOPWORDS]
    return list(dict.fromkeys(words))


def grep_ranking(root: Path, settings: Settings, question: str, limit: int = 10) -> list[tuple[str, None]]:
    """Files ranked by total case-insensitive keyword matches (ripgrep when present)."""
    terms = keywords(question)
    if not terms:
        return []
    rg = find_executable("rg")
    counts = _rg_counts(rg, root, terms) if rg else None
    if counts is None:
        counts = _python_counts(root, settings, terms)
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [(file, None) for file, _ in ranked[:limit]]


def _rg_counts(rg: str, root: Path, terms: list[str]) -> Counter[str] | None:
    counts: Counter[str] = Counter()
    for term in terms:
        try:
            done = subprocess.run(
                [rg, "--count-matches", "--ignore-case", "--fixed-strings", "--no-messages", term, "."],
                cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=RG_TIMEOUT_S, check=False,
            )  # fmt: skip
        except (OSError, subprocess.TimeoutExpired):
            return None
        for line in done.stdout.splitlines():
            path, _, number = line.rpartition(":")
            if number.isdigit():
                counts[path.removeprefix("./").replace("\\", "/")] += int(number)
    return counts


def _python_counts(root: Path, settings: Settings, terms: list[str]) -> Counter[str]:
    lowered = [t.lower() for t in terms]
    counts: Counter[str] = Counter()
    for source in walk(root, settings):
        text = source.text.lower()
        total = sum(text.count(term) for term in lowered)
        if total:
            counts[source.rel_path] = total
    return counts
