"""`ken chat` failure paths and input edge cases (review fixes for P11)."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest
from textual.widgets import Markdown, Static

from fakes import FakeEmbedder, FakeLLM
from ken.config import load_settings
from ken.errors import OllamaRequestFailed
from ken.models.profiles import get_profile
from ken.store.indexer import add_folder
from ken.tui.app import ChatApp, ChatInput
from ken.tui.session import ChatSession, Turn


@pytest.fixture
def parts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    (tmp_path / "config.py").write_text("def merge_settings(a, b):\n    return {**a, **b}\n", encoding="utf-8")
    settings = load_settings(env={})
    embedder = FakeEmbedder(profile=get_profile(settings.embed.model))
    index, _ = add_folder(tmp_path, settings, embedder)
    return index, embedder, settings


def _session(parts, llm) -> ChatSession:
    index, embedder, settings = parts
    return ChatSession(index, embedder, llm, settings)


async def _send(app: ChatApp, pilot, line: str, wait: bool = True) -> None:
    app.query_one(ChatInput).load_text(line)
    await pilot.press("enter")
    if wait:
        await app.workers.wait_for_complete()
    await pilot.pause()


def _texts(app: ChatApp) -> list[str]:
    return [str(w.content) for w in app.query(Static)]


class Raising(FakeLLM):
    def __init__(self, exc: Exception, before: list[str]) -> None:
        super().__init__()
        self.exc, self.before = exc, before

    def stream(self, messages, options=None):
        yield from self.before
        raise self.exc


@pytest.mark.asyncio
async def test_unexpected_error_does_not_leave_chat_busy(parts) -> None:
    app = ChatApp(_session(parts, Raising(ValueError("boom"), [])))
    async with app.run_test() as pilot:
        await _send(app, pilot, "how are config files merged?")
        assert not app.busy and any("unexpected error: ValueError: boom" in t for t in _texts(app))


@pytest.mark.asyncio
async def test_ollama_failure_mid_stream_keeps_partial_answer(parts) -> None:
    llm = Raising(OllamaRequestFailed("Connection to Ollama broke mid-stream"), ["Partial ", "answer"])
    app = ChatApp(_session(parts, llm))
    async with app.run_test() as pilot:
        await _send(app, pilot, "how are config files merged?")
        assert not app.busy
        assert any(m.source == "Partial answer" for m in app.query(Markdown))
        assert any("broke mid-stream" in t for t in _texts(app))


class Slow(FakeLLM):
    """Streams until told to stop; records how many tokens were produced and whether it was closed."""

    def __init__(self) -> None:
        super().__init__()
        self.produced = 0
        self.closed = threading.Event()

    def stream(self, messages, options=None):
        try:
            while self.produced < 10_000:
                self.produced += 1
                threading.Event().wait(0.005)
                yield "tok "
        finally:
            self.closed.set()


@pytest.mark.asyncio
async def test_exit_mid_stream_stops_the_stream(parts) -> None:
    llm = Slow()
    app = ChatApp(_session(parts, llm))
    async with app.run_test() as pilot:
        await _send(app, pilot, "how are config files merged?", wait=False)
        await pilot.pause(0.2)
        assert app.busy
        await _send(app, pilot, "/exit", wait=False)
    assert llm.closed.wait(5) and llm.produced < 10_000


@pytest.mark.asyncio
async def test_question_typed_while_busy_is_kept(parts) -> None:
    llm = Slow()
    app = ChatApp(_session(parts, llm))
    async with app.run_test() as pilot:
        await _send(app, pilot, "first question about merging", wait=False)
        await pilot.pause(0.1)
        await _send(app, pilot, "second question", wait=False)
        assert app.query_one(ChatInput).text == "second question"
        assert any("Still answering" in t for t in _texts(app))
        await pilot.press("ctrl+q")
    assert llm.closed.wait(5)


@pytest.mark.asyncio
async def test_newline_keys_and_draft_restore(parts) -> None:
    app = ChatApp(_session(parts, FakeLLM()))
    async with app.run_test() as pilot:
        await _send(app, pilot, "/help")
        box = app.query_one(ChatInput)
        box.load_text("line one")
        box.move_cursor(box.document.end)
        await pilot.press("ctrl+n")
        await pilot.press("t", "w", "o")
        assert box.text == "line one\ntwo"
        box.load_text("my draft")
        await pilot.press("up")
        assert box.text == "/help"
        await pilot.press("down")
        assert box.text == "my draft"


@pytest.mark.asyncio
async def test_ctrl_q_quits_and_markup_is_shown_literally(parts) -> None:
    app = ChatApp(_session(parts, FakeLLM()))
    async with app.run_test() as pilot:
        await _send(app, pilot, "/search [bold]merge[/]")
        assert any("/search [bold]merge[/]" in t for t in _texts(app))
        await pilot.press("ctrl+q")
    assert app.return_code == 0


@pytest.mark.asyncio
async def test_answer_markdown_never_opens_links(parts) -> None:
    app = ChatApp(_session(parts, FakeLLM(token_scripts=[["See [docs](https://example.invalid) [1]."]])))
    async with app.run_test() as pilot:
        await _send(app, pilot, "how are config files merged?")
        answers = [m for m in app.query(Markdown) if m.source]
        assert answers and all(not m._open_links for m in answers)


def _with_turn(parts, llm) -> ChatSession:
    session = _session(parts, llm)
    turn = Turn("how are configs merged?", None, "By `merge_settings`.", (), None, ())  # type: ignore[arg-type]
    session.turns.append(turn)
    return session


@pytest.mark.parametrize(
    "question,expected",
    [
        ("where is it called?", True),
        ("and the tests?", True),
        ("why?", True),
        ("what does merge_settings do?", False),
        ("how do I add a new tool to this repo", False),
        ("explain the retry logic in other modules", False),
        ("and load_settings?", False),
    ],
)
def test_needs_rewrite(parts, question: str, expected: bool) -> None:
    assert _with_turn(parts, FakeLLM()).needs_rewrite(question) is expected
    assert _session(parts, FakeLLM()).needs_rewrite(question) is False  # first question: never


def test_rewrite_strips_think_tags_and_wraps_history(parts) -> None:
    llm = FakeLLM(token_scripts=[["<think>hmm, the user", " means merge</think>\n", "Where is merge_settings called?"]])
    assert _with_turn(parts, llm).rewrite("where is it called?") == "Where is merge_settings called?"
    prompt = llm.received[-1][-1].content
    assert "<history>" in prompt and "</history>" in prompt
    assert _with_turn(parts, FakeLLM(token_scripts=[["<think>never closed"]])).rewrite("where is it?") is None
