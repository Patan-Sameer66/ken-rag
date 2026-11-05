"""`ken ask` pieces with FakeLLM: citations post-check, confined tools, agent step cap, one-shot prompt, CLI."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from fakes import FakeEmbedder, FakeLLM
from ken.answer import agent as agent_mod
from ken.answer.citations import Source, check, cited_numbers
from ken.answer.context import count_tokens
from ken.answer.oneshot import prepare
from ken.answer.prompt import FINAL_NUDGE, NOT_FOUND
from ken.answer.tools import ToolBox
from ken.cli.app import app
from ken.config import load_settings
from ken.models.llm import ToolCall, ToolTurn
from ken.models.profiles import get_profile
from ken.models.types import ModelInfo
from ken.search.types import SearchResult
from ken.store.indexer import add_folder

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "ingest"


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    root = tmp_path / "proj"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "config.py").write_text(
        "def merge_settings(base, override):\n    '''Deep-merge two config dicts.'''\n"
        "    out = dict(base)\n    out.update(override)\n    return out\n\n\n"
        "MAX_RETRY_COUNT = 3\n",
        encoding="utf-8",
    )
    (root / "notes.md").write_text("# Notes\n\nConfig files are merged in layers.\n", encoding="utf-8")
    shutil.copy(FIXTURES / "two_pages.pdf", root / "two_pages.pdf")
    shutil.copy(FIXTURES / "three_cells.ipynb", root / "three_cells.ipynb")
    (root / "secret_dir").mkdir()
    (root / "secret_dir" / "hidden.py").write_text("def hidden():\n    return 1\n", encoding="utf-8")
    settings = load_settings(env={})
    embedder = FakeEmbedder(profile=get_profile(settings.embed.model))
    index, _ = add_folder(root, settings, embedder)
    return index, embedder, settings


# -- citations ---------------------------------------------------------------------------------

SOURCES = (
    Source(1, "pkg/config.py:1-5", "merge_settings", "def merge_settings(base, override):\n    out = dict(base)"),
    Source(2, "notes.md:1-3", None, "Config files are merged in layers."),
)


def test_invalid_citation_flagged() -> None:
    report = check("It deep-merges dicts [1]. See also [9].", SOURCES)
    assert report.invalid == (9,) and [s.number for s in report.cited] == [1] and not report.ok


def test_unverified_identifier_flagged() -> None:
    report = check("`merge_settings` copies `base` [1]. It also calls `deep_copy_all` [1].", SOURCES)
    assert report.unverified == ((1, "deep_copy_all"),)


def test_ranges_lists_and_uncited() -> None:
    assert cited_numbers("see [1, 3] and [4-6] and [2]") == [1, 3, 4, 5, 6, 2]
    assert check(f"It is {NOT_FOUND}.", SOURCES).uncited
    assert not check("nothing", ()).uncited


def test_pdf_and_notebook_locations() -> None:
    def result(**kw) -> SearchResult:
        base = dict(rel_path="doc.pdf", line_start=1, line_end=9, page=None, cell=None, symbol_name=None,
                    symbol_type="doc", parent_symbol=None, language=None, score=1.0, snippet="")  # fmt: skip
        return SearchResult(**{**base, **kw})

    assert result(page=12, page_end=13).location == "doc.pdf p.12\u201313"
    assert result(page=3, page_end=3).location == "doc.pdf p.3"
    assert result(rel_path="nb.ipynb", cell=4, line_start=7, line_end=9).location == "nb.ipynb cell 4 (lines 7-9)"


def test_pdf_and_notebook_sources_end_to_end(project) -> None:
    index, embedder, settings = project
    prepared = prepare(index, embedder, FakeLLM(), settings, "page two text of the pdf and count rows notebook")
    locations = [s.location for s in prepared.sources]
    assert any(" p." in loc for loc in locations if loc.startswith("two_pages.pdf"))
    assert any(" cell " in loc for loc in locations if loc.startswith("three_cells.ipynb"))


# -- tools -------------------------------------------------------------------------------------


def _toolbox(project) -> ToolBox:
    index, embedder, settings = project
    return ToolBox(index, embedder, settings, max_output_tokens=2000)


@pytest.mark.parametrize("path", ["../../etc/passwd", "/etc/passwd", "C:/Windows/win.ini", "pkg/../../x.py", "..\\x"])
def test_read_lines_rejects_paths_outside_root(project, path: str) -> None:
    out = _toolbox(project).call(ToolCall("read_lines", {"path": path}))
    assert out.startswith("error:") and "outside the project" in out


def test_read_lines_rejects_unindexed_and_now_ignored(project) -> None:
    index, _, _ = project
    box = _toolbox(project)
    assert "not an indexed file" in box.call(ToolCall("read_lines", {"path": "missing.py"}))
    assert "def hidden" in box.call(ToolCall("read_lines", {"path": "secret_dir/hidden.py"}))
    (index.root / ".kenignore").write_text("secret_dir/\n", encoding="utf-8")
    fresh = _toolbox(project)
    assert "not an indexed file" in fresh.call(ToolCall("read_lines", {"path": "secret_dir/hidden.py"}))
    assert fresh.call(ToolCall("grep", {"text": "def hidden"})).startswith("No indexed line")


def test_read_lines_range_and_sources(project) -> None:
    box = _toolbox(project)
    out = box.call(ToolCall("read_lines", {"path": "./pkg/config.py", "start": 2, "end": "3"}))
    assert out.startswith("[1] pkg/config.py:2-3") and "Deep-merge" in out
    assert box.sources[0].location == "pkg/config.py:2-3"
    assert "error" in box.call(ToolCall("read_lines", {"path": "pkg/config.py", "start": "x"}))


def test_grep_literal_with_underscore_and_unknown_tool(project) -> None:
    box = _toolbox(project)
    out = box.call(ToolCall("grep", {"text": "MAX_RETRY"}))
    assert "pkg/config.py:8-8" in out and "8: MAX_RETRY_COUNT = 3" in out
    assert "No indexed line" in box.call(ToolCall("grep", {"text": "MAXxRETRY"}))  # `_` is not a wildcard
    assert "unknown tool" in box.call(ToolCall("rm", {}))


# -- agent loop --------------------------------------------------------------------------------


def _search_turn(i: int) -> ToolTurn:
    return ToolTurn("", (ToolCall("search", {"query": f"config merge {i}"}),))


def test_agent_step_cap_enforced(project) -> None:
    index, embedder, settings = project
    llm = FakeLLM(tool_turns=[_search_turn(i) for i in range(20)])
    steps: list[int] = []
    outcome = agent_mod.run_agent(
        index, embedder, llm, settings, "how are configs merged?", on_step=lambda s, c: steps.append(s)
    )
    assert outcome.capped and outcome.steps == agent_mod.MAX_STEPS and outcome.answer is None
    assert len(llm.received) == agent_mod.MAX_STEPS and len(llm.tool_turns) == 20 - agent_mod.MAX_STEPS
    assert outcome.final_messages[-1].content == FINAL_NUDGE and outcome.sources
    assert steps == list(range(1, agent_mod.MAX_STEPS + 1))


def test_agent_answers_when_model_stops_calling_tools(project) -> None:
    index, embedder, settings = project
    llm = FakeLLM(tool_turns=[_search_turn(0), ToolTurn("Merged by `merge_settings` [1].", ())])
    outcome = agent_mod.run_agent(index, embedder, llm, settings, "how are configs merged?")
    assert outcome.answer == "Merged by `merge_settings` [1]." and outcome.steps == 1 and not outcome.capped


def test_oneshot_prompt_fits_window_and_has_map(project) -> None:
    index, embedder, settings = project
    llm = FakeLLM(model_info=ModelInfo(name="f", context_length=4096, supports_tools=False))
    prepared = prepare(index, embedder, llm, settings, "how are config files merged?")
    user = prepared.messages[-1].content
    assert "Repository map" in user and "Sources:" in user and "[1]" in user
    total = sum(count_tokens(m.content) for m in prepared.messages)
    assert total <= 4096 - settings.llm.answer_reserve_tokens


# -- CLI ---------------------------------------------------------------------------------------


def _patch_cli(monkeypatch: pytest.MonkeyPatch, llm: FakeLLM, embedder: FakeEmbedder, root: Path) -> None:
    import ken.cli.commands.ask as ask_cmd

    llm.close = lambda: None  # type: ignore[attr-defined]
    monkeypatch.setattr(ask_cmd, "create_llm", lambda s: llm)
    monkeypatch.setattr(ask_cmd, "create_embedder", lambda s: embedder)
    monkeypatch.chdir(root)


def test_cli_ask_one_shot_flags_bad_citations(project, monkeypatch: pytest.MonkeyPatch) -> None:
    index, embedder, _ = project
    llm = FakeLLM(token_scripts=[["Configs are merged ", "by `merge_settings` [1]. ", "Also [9]."]])
    _patch_cli(monkeypatch, llm, embedder, index.root)
    result = CliRunner().invoke(app, ["ask", "--one-shot", "how are config files merged?"])
    assert result.exit_code == 0, result.output
    assert "Sources" in result.output and "[9]" in result.output and "do not exist" in result.output


def test_cli_ask_falls_back_without_tools(project, monkeypatch: pytest.MonkeyPatch) -> None:
    index, embedder, _ = project
    llm = FakeLLM(
        token_scripts=[["It is ", NOT_FOUND, "."]],
        model_info=ModelInfo(name="f", context_length=8192, supports_tools=False),
    )
    _patch_cli(monkeypatch, llm, embedder, index.root)
    result = CliRunner().invoke(app, ["ask", "what is the meaning of life?"])
    assert result.exit_code == 0 and "no tool calling" in result.output and "cites no sources" in result.output
