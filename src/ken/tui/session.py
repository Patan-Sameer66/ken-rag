"""Chat logic behind `ken chat`, independent of Textual (unit-testable with FakeLLM).

Each turn: follow-up rewrite to a standalone query (skipped when the question already looks standalone,
spec v3 B.9) -> one-shot retrieval + grounded prompt (repo map on the first turn only) -> streamed answer
-> citation post-check. `/search` runs retrieval without the LLM.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from ken.answer.citations import CitationReport, Source, check
from ken.answer.oneshot import prepare, stream_answer
from ken.config import Settings
from ken.models.embedder import Embedder
from ken.models.llm import GenOptions, LLMBackend, Message
from ken.search.hybrid import search
from ken.search.types import SearchResponse
from ken.store.db import Index

REWRITE_MAX_TOKENS = 96
REWRITE_HISTORY_TURNS = 2
REWRITE_ANSWER_CHARS = 400
MAX_REWRITE_CHARS = 300
STANDALONE_MIN_WORDS = 4
SEARCH_K = 8
REFERRING_WORDS = frozenset(
    {"it", "its", "it's", "that", "this", "they", "them", "their", "those", "these", "there",
     "same", "above", "previous", "earlier", "also", "else", "another", "other"}
)  # fmt: skip
_WORD = re.compile(r"[A-Za-z']+")

REWRITE_SYSTEM = (
    "Rewrite the user's follow-up into ONE standalone question about the codebase, resolving words like "
    "'it' or 'that' from the conversation. Keep code identifiers exactly. Output only the question."
)

TokenFn = Callable[[str], None]


@dataclass(frozen=True)
class Turn:
    question: str
    standalone: str | None  # rewritten query used for retrieval (None = question used as is)
    answer: str
    sources: tuple[Source, ...]
    report: CitationReport
    notes: tuple[str, ...]


class ChatSession:
    def __init__(self, index: Index, embedder: Embedder | None, llm: LLMBackend, settings: Settings) -> None:
        self.index, self.embedder, self.llm, self.settings = index, embedder, llm, settings
        self.turns: list[Turn] = []

    def clear(self) -> None:
        self.turns = []

    @property
    def last_sources(self) -> tuple[Source, ...]:
        return self.turns[-1].sources if self.turns else ()

    def needs_rewrite(self, question: str) -> bool:
        if not self.turns:
            return False
        words = [w.lower() for w in _WORD.findall(question)]
        return len(words) < STANDALONE_MIN_WORDS or any(w in REFERRING_WORDS for w in words)

    def rewrite(self, question: str) -> str | None:
        """Standalone version of a follow-up, or None when the question is used as is."""
        if not self.needs_rewrite(question):
            return None
        context = []
        for turn in self.turns[-REWRITE_HISTORY_TURNS:]:
            context.append(f"User: {turn.standalone or turn.question}")
            context.append(f"Assistant: {turn.answer[:REWRITE_ANSWER_CHARS]}")
        messages = [
            Message("system", REWRITE_SYSTEM),
            Message("user", "\n".join(context) + f"\n\nFollow-up: {question}\n\nStandalone question:"),
        ]
        options = GenOptions(temperature=0.0, max_tokens=REWRITE_MAX_TOKENS)
        text = "".join(self.llm.stream(messages, options)).strip().strip('"').strip()
        first_line = text.split("\n", 1)[0].strip()[:MAX_REWRITE_CHARS]
        return first_line if first_line and first_line.lower() != question.lower() else None

    def ask(self, question: str, on_token: TokenFn | None = None, standalone: str | None = None) -> Turn:
        """Answer one question (pass `standalone` from `rewrite` to avoid rewriting twice)."""
        query = standalone or question
        prepared = prepare(self.index, self.embedder, self.llm, self.settings, query, with_map=not self.turns)
        parts: list[str] = []
        for piece in stream_answer(self.llm, prepared, self.settings):
            parts.append(piece)
            if on_token is not None:
                on_token(piece)
        answer = "".join(parts)
        turn = Turn(question, standalone, answer, prepared.sources, check(answer, prepared.sources), prepared.notes)
        self.turns.append(turn)
        return turn

    def search(self, query: str) -> SearchResponse:
        return search(
            self.index,
            self.embedder,
            query,
            k=SEARCH_K,
            config=self.settings.search,
            snippet_lines=self.settings.mcp.snippet_max_lines,
            snippet_chars=self.settings.mcp.snippet_max_chars,
        )
