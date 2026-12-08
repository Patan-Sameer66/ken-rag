"""`ken chat` with Textual's Pilot and FakeLLM: slash commands, streaming, history, follow-up rewrite."""

from __future__ import annotations

from pathlib import Path

import pytest
from textual.widgets import Collapsible, Markdown, Static

from fakes import FakeEmbedder, FakeLLM
from ken.config import load_settings
from ken.models.profiles import get_profile
from ken.store.indexer import add_folder
from ken.tui.app import ChatApp, ChatInput
from ken.tui.session import ChatSession


@pytest.fixture
def session_parts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    (tmp_path / "config.py").write_text(
        "def merge_settings(base, override):\n    '''Deep-merge two config dicts.'''\n"
        "    return {**base, **override}\n",
        encoding="utf-8",
    )
    (tmp_path / "retry.py").write_text("def retry_request(fn):\n    return fn()\n", encoding="utf-8")
    settings = load_settings(env={})
    embedder = FakeEmbedder(profile=get_profile(settings.embed.model))
    index, _ = add_folder(tmp_path, settings, embedder)
    return index, embedder, settings


def _app(session_parts, scripts: list[list[str]]) -> ChatApp:
    index, embedder, settings = session_parts
    return ChatApp(ChatSession(index, embedder, FakeLLM(token_scripts=scripts), settings))


async def _send(app: ChatApp, pilot, line: str) -> None:
    box = app.query_one(ChatInput)
    box.load_text(line)
    await pilot.press("enter")
    await app.workers.wait_for_complete()
    await pilot.pause()


def _texts(app: ChatApp) -> list[str]:
    return [str(w.content) for w in app.query(Static)]


@pytest.mark.asyncio
async def test_streams_all_tokens_and_shows_latency(session_parts) -> None:
    tokens = ["Configs ", "are ", "merged ", "by ", "`merge_settings` ", "[1]", "."]
    app = _app(session_parts, [tokens])
    async with app.run_test() as pilot:
        await _send(app, pilot, "how are config files merged?")
        answers = [m for m in app.query(Markdown) if m.source]
        assert answers and answers[-1].source == "".join(tokens)
        assert any(t.startswith("first token") and "total" in t for t in _texts(app))
        assert app.query(Collapsible)  # collapsible sources under the answer
        assert app.session.turns[0].report.cited


@pytest.mark.asyncio
async def test_uncited_answer_still_shows_retrieved_sources(session_parts) -> None:
    app = _app(session_parts, [["Configs are merged by merge_settings."]])  # no [n] at all
    async with app.run_test() as pilot:
        await _send(app, pilot, "how are config files merged?")
        titles = [str(c.title) for c in app.query(Collapsible)]
        assert any(t.startswith("Retrieved") for t in titles)
        assert any("cites no sources" in t for t in _texts(app))


@pytest.mark.asyncio
async def test_follow_up_rewrite_is_shown(session_parts) -> None:
    scripts = [["Merged by `merge_settings` [1]."], ["Where is merge_settings called?"], ["Nowhere [1]."]]
    app = _app(session_parts, scripts)
    async with app.run_test() as pilot:
        await _send(app, pilot, "how are config files merged?")
        await _send(app, pilot, "where is it called?")
        assert any("searching for: Where is merge_settings called?" in t for t in _texts(app))
        assert app.session.turns[-1].standalone == "Where is merge_settings called?"


@pytest.mark.asyncio
async def test_standalone_question_is_not_rewritten(session_parts) -> None:
    app = _app(session_parts, [["Answer one [1]."], ["Answer two [1]."]])
    async with app.run_test() as pilot:
        await _send(app, pilot, "how are config files merged?")
        await _send(app, pilot, "how does retry_request handle failures in requests?")
        last = app.session.turns[-1]
        assert last.standalone is None and last.answer == "Answer two [1]."


@pytest.mark.asyncio
async def test_up_arrow_recalls_previous_input(session_parts) -> None:
    app = _app(session_parts, [])
    async with app.run_test() as pilot:
        await _send(app, pilot, "/help")
        await _send(app, pilot, "/sources")
        box = app.query_one(ChatInput)
        await pilot.press("up")
        assert box.text == "/sources"
        await pilot.press("up")
        assert box.text == "/help"
        await pilot.press("down")
        assert box.text == "/sources"


@pytest.mark.asyncio
async def test_slash_commands(session_parts) -> None:
    app = _app(session_parts, [["Merged [1]."]])
    async with app.run_test() as pilot:
        await _send(app, pilot, "/sources")
        assert any("No sources yet" in t for t in _texts(app))
        await _send(app, pilot, "/search retry request")
        assert any(t.startswith("/search retry request") and "retry.py" in t for t in _texts(app))
        await _send(app, pilot, "/help")
        assert sum("Commands:" in t for t in _texts(app)) >= 2
        await _send(app, pilot, "/bogus")
        assert any("Unknown command" in t for t in _texts(app))
        await _send(app, pilot, "how are config files merged?")
        await _send(app, pilot, "/sources")
        assert any(t.startswith("Sources of the last answer") for t in _texts(app))
        await _send(app, pilot, "/clear")
        assert app.session.turns == [] and _texts(app) == ["Conversation cleared."]
        await _send(app, pilot, "/exit")
        assert app.return_code == 0
