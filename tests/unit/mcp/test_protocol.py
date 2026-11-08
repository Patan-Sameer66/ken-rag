"""MCP protocol tests: in-process client for tool shapes, real stdio subprocess for transport safety."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import anyio
import pytest
from mcp import Client
from mcp.client.stdio import StdioServerParameters

from ken.mcp.server import build_server

HELPER = Path(__file__).resolve().parents[2] / "mcp_stdio_server.py"
STDIO_TIMEOUT_S = 60


def _text(result) -> str:
    return "\n".join(block.text for block in result.content if getattr(block, "type", "") == "text")


async def _in_process(service, calls):
    async with Client(build_server(service)) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
        results = [await client.call_tool(name, args) for name, args in calls]
    return tools, results


def test_tools_listed_with_agent_descriptions(repo: Path, make_service) -> None:
    tools, _ = anyio.run(_in_process, make_service(repo), [])
    assert set(tools) == {"ken_search", "ken_find_symbol", "ken_status"}
    assert "don't know the exact" in tools["ken_search"].description
    assert tools["ken_search"].annotations.read_only_hint is True
    props = tools["ken_search"].input_schema["properties"]
    assert {"query", "k", "lang", "path_glob", "symbol_type"} <= set(props)


def test_tool_calls_return_text_and_structured(repo: Path, make_service) -> None:
    calls = [
        ("ken_search", {"query": "retry failed HTTP requests"}),
        ("ken_find_symbol", {"name": "TokenStore"}),
        ("ken_status", {}),
    ]
    _, (search, symbol, status) = anyio.run(_in_process, make_service(repo), calls)
    assert not search.is_error and "net.py:" in _text(search)
    assert search.structured_content["results"][0]["location"]
    assert not symbol.is_error and symbol.structured_content["results"][0]["rel_path"] == "auth/tokens.py"
    assert not status.is_error and status.structured_content["files"] == 3


def test_no_index_is_tool_error_not_crash(tmp_path: Path, make_service) -> None:
    (tmp_path / "empty").mkdir()
    _, (result, again) = anyio.run(
        _in_process, make_service(tmp_path / "empty"), [("ken_search", {"query": "x"}), ("ken_status", {})]
    )
    assert result.is_error and "ken add ." in _text(result)
    assert again.is_error  # server still answering


def test_bad_arguments_are_tool_errors(repo: Path, make_service) -> None:
    _, (bad_k, bad_type) = anyio.run(
        _in_process,
        make_service(repo),
        [("ken_search", {"query": "x", "k": 999}), ("ken_search", {"query": "x", "symbol_type": "banana"})],
    )
    assert bad_k.is_error and bad_type.is_error


async def _stdio(root: Path, config: Path, mode: str, calls):
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(HELPER), str(root), str(config), mode],
        env={"GIT_CEILING_DIRECTORIES": os.environ.get("GIT_CEILING_DIRECTORIES", ""), "PYTHONUTF8": "1"},
        cwd=str(root),
    )
    with anyio.fail_after(STDIO_TIMEOUT_S):
        async with Client(params) as client:
            return [await client.call_tool(name, args) for name, args in calls]


def test_stdio_stdout_stays_clean_during_auto_refresh(repo: Path, isolated_global_config: Path) -> None:
    target = repo / "net.py"
    target.write_text("def circuit_breaker_open():\n    return True\n", encoding="utf-8")
    later = time.time() + 5
    os.utime(target, (later, later))
    calls = [
        ("ken_search", {"query": "circuit_breaker_open"}),  # triggers re-index -> noisy embedder writes stdout
        ("ken_find_symbol", {"name": "circuit_breaker_open"}),
        ("ken_status", {}),
    ]
    search, symbol, status = anyio.run(_stdio, repo, isolated_global_config, "noisy", calls)
    assert not search.is_error and search.structured_content["refreshed_files"] == 1
    assert symbol.structured_content["results"][0]["rel_path"] == "net.py"
    assert status.structured_content["stale_files"] == 0


def test_stdio_stays_clean_when_refresh_parses_a_pdf(repo: Path, isolated_global_config: Path) -> None:
    # the PDF is parsed in a spawned child process: it must not touch the protocol stdout
    pdf_bytes = (Path(__file__).parents[2] / "fixtures" / "ingest" / "two_pages.pdf").read_bytes()
    (repo / "manual.pdf").write_bytes(pdf_bytes)
    calls = [("ken_search", {"query": "page two text"}), ("ken_status", {})]
    search, status = anyio.run(_stdio, repo, isolated_global_config, "ok", calls)
    assert not search.is_error and search.structured_content["refreshed_files"] == 1
    assert any(r["rel_path"] == "manual.pdf" for r in search.structured_content["results"])
    assert status.structured_content["stale_files"] == 0


def test_stdio_ollama_down(repo: Path, isolated_global_config: Path) -> None:
    calls = [("ken_find_symbol", {"name": "getUserToken"}), ("ken_search", {"query": "getUserToken"})]
    symbol, search = anyio.run(_stdio, repo, isolated_global_config, "down", calls)
    assert not symbol.is_error and symbol.structured_content["results"]
    assert not search.is_error and search.structured_content["degraded"] is True
    assert "keyword only" in _text(search)


@pytest.mark.parametrize("flag", ["--no-auto-refresh"])
def test_cli_mcp_rejects_missing_project(tmp_path: Path, flag: str) -> None:
    from typer.testing import CliRunner

    from ken.cli.app import app

    result = CliRunner().invoke(app, ["mcp", "--project", str(tmp_path / "nope"), flag])
    assert result.exit_code != 0
