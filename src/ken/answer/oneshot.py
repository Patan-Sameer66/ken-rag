"""One-shot answer: retrieve -> small-to-big context under budget -> grounded prompt -> stream."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from ken.answer.citations import Source, sources_from_pack
from ken.answer.context import build_context
from ken.answer.prompt import GROUNDED_SYSTEM, grounded_messages, plan_budget
from ken.answer.repomap import build_repo_map
from ken.config import Settings
from ken.mcp.guard import ServeGuard
from ken.models.embedder import Embedder
from ken.models.llm import GenOptions, LLMBackend, Message
from ken.search.hybrid import search
from ken.store.db import Index

ASK_K = 8  # chunks retrieved before packing (the budget decides how many reach the model)


@dataclass(frozen=True)
class Prepared:
    messages: tuple[Message, ...]
    sources: tuple[Source, ...]
    notes: tuple[str, ...]
    num_ctx: int
    dropped: int  # retrieved chunks that did not fit the budget


def prepare(
    index: Index,
    embedder: Embedder | None,
    llm: LLMBackend,
    settings: Settings,
    question: str,
    *,
    with_map: bool = True,
) -> Prepared:
    num_ctx = llm.num_ctx()
    budget = plan_budget(num_ctx, settings.llm.answer_reserve_tokens, GROUNDED_SYSTEM, question, with_map=with_map)
    response = search(
        index,
        embedder,
        question,
        k=max(ASK_K, settings.search.k),
        config=settings.search,
        snippet_lines=10_000,  # the context builder re-reads full chunk lines; snippets are only a fallback
        snippet_chars=100_000,
    )
    # Same serve-time guard as MCP: an old index must not leak now-ignored or secret-bearing chunks.
    guard = ServeGuard.for_root(index.root, settings)
    results, withheld = guard.filter(response.results)
    notes = response.notes + ((f"{withheld} result(s) withheld by current ignore/secret rules.",) if withheld else ())
    pack = build_context(index, results, budget.context)
    repo_map = build_repo_map(index, budget.repo_map, guard.path_allowed) if budget.repo_map else ""
    return Prepared(
        messages=tuple(grounded_messages(question, pack.render(), repo_map)),
        sources=sources_from_pack(pack),
        notes=notes,
        num_ctx=num_ctx,
        dropped=pack.dropped,
    )


def stream_answer(llm: LLMBackend, prepared: Prepared, settings: Settings) -> Iterator[str]:
    options = GenOptions(num_ctx=prepared.num_ctx, max_tokens=settings.llm.answer_reserve_tokens)
    yield from llm.stream(prepared.messages, options)
