from __future__ import annotations

import json
from pathlib import Path

import pytest

from ken.errors import ConfigError
from ken.eval.agent_bench import (
    KEN_TOOLS,
    Task,
    claude_command,
    load_spec,
    mcp_config,
    missing_paths,
    parse_stream,
    to_markdown,
)

TASKS = Path(__file__).resolve().parents[3] / "eval" / "agent-bench" / "tasks.yaml"
REPO = TASKS.parents[2]
TASK = Task("a01", "Where are results combined?", ("src/ken/search/hybrid.py",))


def _events(answer: str, tools: list[str], subtype: str = "success") -> list[str]:
    content = [{"type": "tool_use", "name": n, "input": {}} for n in tools] + [{"type": "text", "text": "..."}]
    usage = {"input_tokens": 100, "output_tokens": 50}
    usage |= {"cache_read_input_tokens": 1000, "cache_creation_input_tokens": 10}
    final = {
        "type": "result",
        "subtype": subtype,
        "is_error": subtype != "success",
        "result": answer,
        "num_turns": 3,
        "duration_ms": 4200,
        "total_cost_usd": 0.0123,
        "usage": usage,
    }
    return [
        json.dumps({"type": "system", "subtype": "init"}),
        json.dumps({"type": "assistant", "message": {"content": content}}),
        "not json at all",
        json.dumps(final),
    ]


def test_shipped_tasks_are_valid_and_point_at_real_files() -> None:
    spec = load_spec(TASKS)
    assert len(spec.tasks) == 20 and spec.commit
    assert all((REPO / p).is_file() for t in spec.tasks for p in t.expect)


def test_parse_stream_counts_tools_tokens_and_scores() -> None:
    events = _events("See `src\\ken\\search\\hybrid.py`.", ["Grep", "mcp__ken__ken_search"])
    result = parse_stream(events, TASK, "with_ken")
    assert result.success and result.tool_calls == 2 and result.ken_calls == 1
    assert result.total_tokens == 1160 and result.turns == 3 and result.seconds == 4.2


def test_failed_or_wrong_answers_are_not_successes() -> None:
    wrong = parse_stream(_events("It is in utils.py", ["Grep"]), TASK, "without_ken")
    assert not wrong.success and wrong.missing == ("src/ken/search/hybrid.py",)
    capped = parse_stream(_events("src/ken/search/hybrid.py", [], subtype="error_max_turns"), TASK, "without_ken")
    assert not capped.success and capped.error == "error_max_turns"
    assert parse_stream([], TASK, "with_ken").error == "no result event"


def _allowed(cmd: list[str]) -> str:
    return cmd[cmd.index("--allowedTools") + 1]


def test_command_and_config_only_give_ken_tools_with_ken(tmp_path: Path) -> None:
    with_cmd = claude_command("claude", TASK, "with_ken", tmp_path / "m.json")
    without_cmd = claude_command("claude", TASK, "without_ken", tmp_path / "m.json")
    assert all(t in _allowed(with_cmd) for t in KEN_TOOLS) and "mcp__ken" not in _allowed(without_cmd)
    assert "Bash" in without_cmd[without_cmd.index("--disallowedTools") + 1] and "--strict-mcp-config" in with_cmd
    assert mcp_config("without_ken", "ken") == {"mcpServers": {}}
    assert mcp_config("with_ken", "/bin/ken")["mcpServers"]["ken"] == {"command": "/bin/ken", "args": ["mcp"]}


def test_report_has_summary_and_every_row() -> None:
    spec = load_spec(TASKS)
    events = _events("src/ken/search/hybrid.py", ["Grep"])
    rows = [parse_stream(events, TASK, c) for c in ("with_ken", "without_ken")]
    md = to_markdown(spec, rows)
    assert "| with_ken | 1/1 |" in md and "| without_ken | 1/1 |" in md and md.count("| a01 |") == 2


def test_bad_specs_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "t.yaml"
    bad.write_text("tasks:\n  - {id: x, prompt: p}\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="needs id, prompt and expect"):
        load_spec(bad)
    assert missing_paths("A/B.py and c.py", ["a/b.py", "d.py"]) == ("d.py",)
