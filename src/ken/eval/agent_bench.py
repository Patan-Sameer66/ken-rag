"""Agent-cost benchmark (P13a): Claude Code on the same tasks with vs without ken's MCP tools.

Pure logic here (tasks, command lines, stream-json parsing, scoring, report); `scripts/agent_bench.py`
runs it. A task succeeds when the final answer names every expected file (path match, case and slash
insensitive) — answers are checked mechanically, never by another model.
"""

from __future__ import annotations

import json
import statistics
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

from ken.errors import ConfigError

Condition = Literal["with_ken", "without_ken"]
CONDITIONS: tuple[Condition, ...] = ("without_ken", "with_ken")
READ_TOOLS = ("Read", "Grep", "Glob", "LS")
KEN_TOOLS = ("mcp__ken__ken_search", "mcp__ken__ken_find_symbol", "mcp__ken__ken_status")
BLOCKED_TOOLS = ("Bash", "Edit", "Write", "MultiEdit", "NotebookEdit", "WebFetch", "WebSearch", "Task")
DEFAULT_MAX_TURNS = 25
ANSWER_INSTRUCTIONS = (
    "Answer the question about this repository. Do not modify any files. "
    "In your final answer, name the relevant file paths relative to the repository root."
)


@dataclass(frozen=True)
class Task:
    id: str
    prompt: str
    expect: tuple[str, ...]  # repo-relative paths the answer must name
    kind: str = "find"


@dataclass(frozen=True)
class BenchSpec:
    name: str
    commit: str | None
    tasks: tuple[Task, ...]


@dataclass(frozen=True)
class RunResult:
    task_id: str
    condition: Condition
    success: bool
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    tool_calls: int = 0
    ken_calls: int = 0
    turns: int = 0
    seconds: float = 0.0
    cost_usd: float = 0.0
    error: str | None = None
    missing: tuple[str, ...] = field(default_factory=tuple)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens + self.cache_read_tokens + self.cache_write_tokens


def load_spec(path: Path) -> BenchSpec:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"Cannot read agent-bench tasks {path}: {exc}") from exc
    tasks = []
    for item in raw.get("tasks", []):
        if not item.get("id") or not item.get("prompt") or not item.get("expect"):
            raise ConfigError(f"Task {item!r} needs id, prompt and expect.")
        expect = tuple(str(e) for e in item["expect"])
        tasks.append(Task(str(item["id"]), str(item["prompt"]), expect, str(item.get("kind", "find"))))
    if len({t.id for t in tasks}) != len(tasks):
        raise ConfigError("Task ids must be unique.")
    return BenchSpec(name=str(raw.get("name", path.stem)), commit=raw.get("commit"), tasks=tuple(tasks))


def claude_command(
    claude: str, task: Task, condition: Condition, mcp_config_path: Path, max_turns: int = DEFAULT_MAX_TURNS
) -> list[str]:
    """Headless Claude Code, read-only tools; ken's MCP tools only in the `with_ken` condition."""
    allowed = READ_TOOLS + (KEN_TOOLS if condition == "with_ken" else ())
    return [
        claude, "-p", f"{ANSWER_INSTRUCTIONS}\n\nQuestion: {task.prompt}",
        "--output-format", "stream-json", "--verbose",
        "--max-turns", str(max_turns),
        "--mcp-config", str(mcp_config_path), "--strict-mcp-config",
        "--allowedTools", ",".join(allowed),
        "--disallowedTools", ",".join(BLOCKED_TOOLS),
    ]  # fmt: skip


def mcp_config(condition: Condition, ken: str) -> dict[str, Any]:
    servers = {"ken": {"command": ken, "args": ["mcp"]}} if condition == "with_ken" else {}
    return {"mcpServers": servers}


def parse_stream(lines: Iterable[str], task: Task, condition: Condition) -> RunResult:
    """Fold Claude Code stream-json events into one RunResult (tool calls counted from tool_use blocks)."""
    tools = ken = 0
    final: dict[str, Any] | None = None
    for line in lines:
        event = _json(line)
        if event.get("type") == "assistant":
            for block in (event.get("message") or {}).get("content") or []:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    tools += 1
                    ken += str(block.get("name", "")).startswith("mcp__ken__")
        elif event.get("type") == "result":
            final = event
    if final is None:
        return RunResult(task.id, condition, False, tool_calls=tools, ken_calls=ken, error="no result event")
    return _result(final, task, condition, tools, ken)


def _result(final: dict[str, Any], task: Task, condition: Condition, tools: int, ken: int) -> RunResult:
    usage = final.get("usage") or {}
    missing = missing_paths(str(final.get("result") or ""), task.expect)
    ok_run = final.get("subtype") == "success" and not final.get("is_error")
    return RunResult(
        task_id=task.id,
        condition=condition,
        success=ok_run and not missing,
        input_tokens=_int(usage.get("input_tokens")),
        output_tokens=_int(usage.get("output_tokens")),
        cache_read_tokens=_int(usage.get("cache_read_input_tokens")),
        cache_write_tokens=_int(usage.get("cache_creation_input_tokens")),
        tool_calls=tools,
        ken_calls=ken,
        turns=_int(final.get("num_turns")),
        seconds=round(_int(final.get("duration_ms")) / 1000, 1),
        cost_usd=float(final.get("total_cost_usd") or 0.0),
        error=None if ok_run else str(final.get("subtype") or "error"),
        missing=missing,
    )


def missing_paths(answer: str, expected: Sequence[str]) -> tuple[str, ...]:
    text = answer.replace("\\", "/").lower()
    return tuple(p for p in expected if p.replace("\\", "/").lower() not in text)


def to_markdown(spec: BenchSpec, results: Sequence[RunResult]) -> str:
    lines = [
        f"# Agent-cost benchmark: {spec.name}",
        "",
        f"Claude Code headless, read-only tools, commit `{spec.commit or '-'}`, {len(spec.tasks)} tasks.",
        "",
        "## Summary",
        "",
        "| condition | success | median tokens | mean tool calls | mean ken calls | median time (s) "
        "| total cost (USD) |",
        "|---|---|---|---|---|---|---|",
    ]
    for condition in CONDITIONS:
        rows = [r for r in results if r.condition == condition]
        if rows:
            lines.append(_summary_row(condition, rows))
    lines += [
        "",
        "## Per task",
        "",
        "| task | condition | ok | tokens | tool calls | ken calls | turns | time (s) | cost | missing / error |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(results, key=lambda r: (r.task_id, r.condition)):
        note = r.error or ", ".join(r.missing)
        lines.append(
            f"| {r.task_id} | {r.condition} | {'yes' if r.success else 'no'} | {r.total_tokens} | {r.tool_calls} "
            f"| {r.ken_calls} | {r.turns} | {r.seconds} | {r.cost_usd:.4f} | {note} |"
        )
    return "\n".join(lines) + "\n"


def _summary_row(condition: str, rows: Sequence[RunResult]) -> str:
    ok = sum(r.success for r in rows)
    return (
        f"| {condition} | {ok}/{len(rows)} | {statistics.median(r.total_tokens for r in rows):.0f} | "
        f"{statistics.mean(r.tool_calls for r in rows):.1f} | {statistics.mean(r.ken_calls for r in rows):.1f} | "
        f"{statistics.median(r.seconds for r in rows):.1f} | {sum(r.cost_usd for r in rows):.2f} |"
    )


def _json(line: str) -> dict[str, Any]:
    try:
        value = json.loads(line)
    except (ValueError, TypeError):
        return {}
    return value if isinstance(value, dict) else {}


def _int(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0
