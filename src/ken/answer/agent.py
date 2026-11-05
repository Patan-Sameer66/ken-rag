"""Agentic `ken ask`: the local model calls ken's read-only tools, at most MAX_STEPS turns, then answers.

If the step cap is hit, the loop stops offering tools and asks for a final answer from the sources
gathered so far (returned as `final_messages` for the caller to stream). Models without tool support
are the caller's cue to use the one-shot path instead (`supports_tools`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ken.answer.citations import Source
from ken.answer.prompt import AGENT_SYSTEM, FINAL_NUDGE, agent_messages, plan_budget
from ken.answer.repomap import build_repo_map
from ken.answer.tools import SPECS, ToolBox
from ken.config import Settings
from ken.models.embedder import Embedder
from ken.models.llm import GenOptions, LLMBackend, Message, ToolCall
from ken.store.db import Index

MAX_STEPS = 6  # spec v3 C.4
MAX_CALLS_PER_STEP = 3

StepFn = Callable[[int, ToolCall], None]


@dataclass(frozen=True)
class AgentOutcome:
    answer: str | None  # the model's final text, or None when `final_messages` must be streamed
    final_messages: tuple[Message, ...] | None
    sources: tuple[Source, ...]
    steps: int  # tool-calling turns used
    capped: bool  # stopped by MAX_STEPS
    num_ctx: int


def supports_tools(llm: LLMBackend) -> bool:
    return bool(llm.info().supports_tools)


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
    budget = plan_budget(num_ctx, settings.llm.answer_reserve_tokens, AGENT_SYSTEM, question, with_map=with_map)
    toolbox = ToolBox(index, embedder, settings, max_output_tokens=budget.context // (max_steps + 1))
    repo_map = build_repo_map(index, budget.repo_map) if budget.repo_map else ""
    messages = agent_messages(question, repo_map)
    options = GenOptions(num_ctx=num_ctx, max_tokens=settings.llm.answer_reserve_tokens)
    for step in range(1, max_steps + 1):
        turn = llm.chat_with_tools(messages, SPECS, options)
        if not turn.tool_calls:
            return AgentOutcome(turn.content, None, tuple(toolbox.sources), step - 1, False, num_ctx)
        calls = turn.tool_calls[:MAX_CALLS_PER_STEP]
        messages.append(Message("assistant", turn.content, tool_calls=calls))
        for call in calls:
            if on_step is not None:
                on_step(step, call)
            messages.append(Message("tool", toolbox.call(call), tool_name=call.name))
    final = (*messages, Message("user", FINAL_NUDGE))
    return AgentOutcome(None, final, tuple(toolbox.sources), max_steps, True, num_ctx)
