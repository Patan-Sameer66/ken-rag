"""Grounding prompts and token budgets for `ken ask` / `ken chat`."""

from __future__ import annotations

from dataclasses import dataclass

from ken.answer.context import count_tokens
from ken.models.llm import Message

NOT_FOUND = "not found in the indexed code"
REPO_MAP_SHARE = 0.15  # of the context budget, first question only
MIN_CONTEXT_TOKENS = 256
ESTIMATE_MARGIN = 0.9  # token counts are estimates (no model tokenizer): keep 10% of the window spare
FRAMING_TOKENS = 64  # message roles / labels

GROUNDED_SYSTEM = (
    "You answer questions about one software project using ONLY the numbered sources provided. "
    "Rules:\n"
    "1. Every claim about the code must cite its source as [n] (e.g. [2] or [1, 3]). Never invent numbers.\n"
    "2. Copy identifiers exactly as they appear in the sources, in `backticks`.\n"
    f"3. If the sources do not contain the answer, say it is {NOT_FOUND} - do not guess.\n"
    "4. Be concise: a direct answer first, then details. Use short code excerpts only when they help."
)

AGENT_SYSTEM = (
    "You answer questions about one software project. You cannot see the code directly: use the tools "
    "to look it up. Tool results are numbered sources [n].\n"
    "Strategy: search by meaning first (search), look up exact names with find_symbol, read more lines "
    "with read_lines, and use grep only for literal strings. Stop calling tools as soon as you can answer.\n"
    "Final answer rules: cite every claim as [n] using the numbers from tool results; copy identifiers "
    f"exactly in `backticks`; if the sources do not contain the answer, say it is {NOT_FOUND}."
)

# Repeated after the question: small models follow the last instruction they read, not the system prompt.
CITE_REMINDER = "Answer from the sources above. End each sentence about the code with its source number, e.g. [1]."

FINAL_NUDGE ="Tool budget used up. Answer now from the sources above, citing [n]."


@dataclass(frozen=True)
class Budget:
    repo_map: int
    context: int


def plan_budget(num_ctx: int, answer_reserve: int, system: str, question: str, *, with_map: bool) -> Budget:
    """Split the window: answer reserve, system + question, optional repo map, retrieved context."""
    overhead = count_tokens(system) + count_tokens(question) + FRAMING_TOKENS
    available = max(0, int((num_ctx - answer_reserve) * ESTIMATE_MARGIN) - overhead)
    repo_map = int(available * REPO_MAP_SHARE) if with_map else 0
    context = available - repo_map
    if context < MIN_CONTEXT_TOKENS:  # tiny window: drop the map before starving the sources
        repo_map, context = 0, available
    return Budget(repo_map=repo_map, context=context)


def grounded_messages(question: str, context: str, repo_map: str = "") -> list[Message]:
    parts = []
    if repo_map:
        parts.append(repo_map)
    parts.append("Sources:\n\n" + (context or "(no matching sources were found)"))
    parts.append(f"Question: {question}")
    parts.append(CITE_REMINDER)
    return [Message("system", GROUNDED_SYSTEM), Message("user", "\n\n".join(parts))]


def agent_messages(question: str, repo_map: str = "") -> list[Message]:
    user = f"{repo_map}\n\nQuestion: {question}" if repo_map else f"Question: {question}"
    return [Message("system", AGENT_SYSTEM), Message("user", user)]
