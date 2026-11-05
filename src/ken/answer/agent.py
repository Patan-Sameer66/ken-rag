"""Agentic `ken ask`: the local model calls ken's read-only tools, at most MAX_STEPS turns, then answers.

The whole conversation is kept inside the window: every tool result is capped to its share of the tokens
still free, and once less than MIN_FREE_TOKENS remain (or the step cap is hit, or the model returns an
empty answer) the loop stops offering tools and asks for a final answer from the sources gathered so
far (`final_messages`, for the caller to stream). Models without tool support use the one-shot path.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ken.answer.citations import Source
from ken.answer.context import count_tokens
from ken.answer.prompt import AGENT_SYSTEM, ESTIMATE_MARGIN, FINAL_NUDGE, agent_messages, plan_budget
from ken.answer.repomap import build_repo_map
from ken.answer.tools import SPECS, ToolBox
from ken.config import Settings
from ken.models.embedder import Embedder
from ken.models.llm import GenOptions, LLMBackend, Message, ToolCall
from ken.store.db import Index

MAX_STEPS = 6  # spec v3 C.4
MAX_CALLS_PER_STEP = 3
MIN_FREE_TOKENS = 400  # below this, stop calling tools and answer
MESSAGE_OVERHEAD_TOKENS = 8  # role/framing per message
TOOLS_SPEC_TOKENS = 400  # rough cost of the tool schemas Ollama injects
SKIPPED_CALLS = f"Only {MAX_CALLS_PER_STEP} tool calls run per turn; the rest were skipped."

StepFn = Callable[[int, ToolCall], None]


@dataclass(frozen=True)
class AgentOutcome:
    answer: str | None  # the model's final text, or None when `final_messages` must be streamed
    final_messages: tuple[Message, ...] | None
    sources: tuple[Source, ...]
    steps: int  # tool-calling turns used
    capped: bool  # stopped by MAX_STEPS or the context limit
    num_ctx: int


def supports_tools(llm: LLMBackend) -> bool:
    return bool(llm.info().supports_tools)


def conversation_tokens(messages: Sequence[Message]) -> int:
    return sum(count_tokens(m.content) + MESSAGE_OVERHEAD_TOKENS for m in messages) + TOOLS_SPEC_TOKENS


def run_agent(
    index: Index,
    embedder: Embedder | None,
    llm: LLMBackend,
    settings: Settings,
    question: str,
    *,
    with_map: bool = True,
    on_step: StepFn | None = None,
    max_steps: int = MAX_STEPS,
) -> AgentOutcome:
    num_ctx = llm.num_ctx()
    reserve = settings.llm.answer_reserve_tokens
    budget = plan_budget(num_ctx, reserve, AGENT_SYSTEM, question, with_map=with_map)
    limit = int((num_ctx - reserve) * ESTIMATE_MARGIN)  # whole conversation, answer reserve excluded
    toolbox = ToolBox(index, embedder, settings, max_output_tokens=budget.context // (max_steps + 1))
    repo_map = build_repo_map(index, budget.repo_map) if budget.repo_map else ""
    messages = agent_messages(question, repo_map)
    options = GenOptions(num_ctx=num_ctx, max_tokens=reserve)
    for step in range(1, max_steps + 1):
        turn = llm.chat_with_tools(messages, SPECS, options)
        if not turn.tool_calls:
            if turn.content.strip():
                return AgentOutcome(turn.content, None, tuple(toolbox.sources), step - 1, False, num_ctx)
            return _final(messages, toolbox, step - 1, num_ctx)  # empty answer: ask once more, no tools
        calls = turn.tool_calls[:MAX_CALLS_PER_STEP]
        messages.append(Message("assistant", turn.content, tool_calls=calls))
        for i, call in enumerate(calls):
            free = limit - conversation_tokens(messages) - count_tokens(FINAL_NUDGE)
            if free < MIN_FREE_TOKENS:
                messages.append(Message("tool", "error: context limit reached; answer now.", tool_name=call.name))
                continue
            if on_step is not None:
                on_step(step, call)
            share = min(toolbox.max_output_tokens, (free - MIN_FREE_TOKENS // 2) // (len(calls) - i))
            messages.append(Message("tool", toolbox.call(call, max_tokens=share), tool_name=call.name))
        if len(turn.tool_calls) > MAX_CALLS_PER_STEP:
            messages.append(Message("user", SKIPPED_CALLS))
        if limit - conversation_tokens(messages) < MIN_FREE_TOKENS:
            return _final(messages, toolbox, step, num_ctx)
    return _final(messages, toolbox, max_steps, num_ctx)


def _final(messages: list[Message], toolbox: ToolBox, steps: int, num_ctx: int) -> AgentOutcome:
    final = (*messages, Message("user", FINAL_NUDGE))
    return AgentOutcome(None, final, tuple(toolbox.sources), steps, True, num_ctx)
