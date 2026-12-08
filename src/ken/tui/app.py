"""`ken chat`: full-screen Textual chat over a `ChatSession`.

Scrollback of question/answer blocks, multi-line input (Enter sends; Ctrl+N / Ctrl+J / Shift+Enter add a
line; Up/Down on the first/last line walk the input history), streamed markdown (code highlighted, links
never opened), a spinner until the first token plus first-token latency, the rewritten follow-up query,
and collapsible sources under each answer. Slash commands: /exit, /clear, /sources, /search <q>, /help.
Quitting mid-answer stops the stream at the next token.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, ClassVar

from textual import events, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.message import Message
from textual.widget import Widget
from textual.widgets import Collapsible, Footer, LoadingIndicator, Markdown, Static, TextArea

from ken.answer.citations import render_retrieved, render_sources
from ken.errors import KenError
from ken.log import get_logger
from ken.tui.session import ChatSession, Turn

RENDER_INTERVAL_S = 0.08  # re-render streamed markdown at most ~12x/s
NEWLINE_KEYS = frozenset({"shift+enter", "ctrl+n", "ctrl+j"})
HELP = (
    "Commands: /search <query> - raw retrieval results · /sources - sources of the last answer · "
    "/clear - forget the conversation · /exit or Ctrl+Q - quit.  Enter sends, Ctrl+N adds a line."
)
_log = get_logger("tui")


class _Cancelled(Exception):
    """Raised inside the token callback to stop a stream when the app is closing."""


def text(content: str, classes: str = "meta") -> Static:
    """Plain text (never parsed as markup: answers and paths contain `[...]`)."""
    return Static(content, classes=classes, markup=False)


class ChatInput(TextArea):
    """Multi-line input with send-on-Enter and shell-like history."""

    @dataclass
    class Submitted(Message):
        text: str

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(soft_wrap=True, show_line_numbers=False, **kwargs)
        self.sent: list[str] = []  # submitted inputs (TextArea.history is its undo stack)
        self._position: int | None = None  # index into `sent` while browsing
        self._draft = ""  # what was typed before browsing started

    async def _on_key(self, event: events.Key) -> None:
        if event.key == "enter":
            event.stop()
            event.prevent_default()
            value = self.text.strip()
            if value:
                if not self.sent or self.sent[-1] != value:
                    self.sent.append(value)
                self._position = None
                self.clear()
                self.post_message(self.Submitted(value))
            return
        if event.key in NEWLINE_KEYS:
            event.stop()
            event.prevent_default()
            self.insert("\n")
            return
        await super()._on_key(event)

    def action_cursor_up(self, select: bool = False) -> None:
        if self.cursor_location[0] == 0 and self.sent and not select:
            if self._position is None:
                self._draft, self._position = self.text, len(self.sent) - 1
            else:
                self._position = max(0, self._position - 1)
            self._show(self.sent[self._position])
            return
        super().action_cursor_up(select)

    def action_cursor_down(self, select: bool = False) -> None:
        last_row = self.document.line_count - 1
        if self._position is not None and self.cursor_location[0] == last_row and not select:
            self._position += 1
            if self._position >= len(self.sent):
                self._position = None
                self._show(self._draft)
            else:
                self._show(self.sent[self._position])
            return
        super().action_cursor_down(select)

    def _show(self, value: str) -> None:
        self.load_text(value)
        self.move_cursor(self.document.end)


@dataclass
class _TurnView:
    rewrite: Static
    spinner: LoadingIndicator
    answer: Markdown
    latency: Static


@dataclass
class _Stream:
    started: float
    text: str = ""
    first: float | None = None
    shown: float = 0.0


class ChatApp(App[None]):
    TITLE = "ken chat"
    CSS = """
    #log { height: 1fr; padding: 0 1; }
    .question { color: $accent; text-style: bold; margin-top: 1; }
    .meta { color: $text-muted; }
    .warn { color: $warning; }
    ChatInput { height: auto; max-height: 8; min-height: 3; }
    LoadingIndicator { height: 1; }
    """
    BINDINGS: ClassVar = [
        Binding("ctrl+q", "quit", "Quit", priority=True),  # TextArea keeps Ctrl+C for copy
        Binding("ctrl+l", "clear", "Clear", priority=True),
    ]

    def __init__(self, session: ChatSession) -> None:
        super().__init__()
        self.session = session
        self.busy = False
        self.closing = False

    def compose(self) -> ComposeResult:
        yield VerticalScroll(text(HELP), id="log")
        yield ChatInput(id="input")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one(ChatInput).focus()

    async def action_quit(self) -> None:
        self.closing = True  # the answer worker stops at its next token
        self.exit()

    # -- input ------------------------------------------------------------------------------------

    def on_chat_input_submitted(self, message: ChatInput.Submitted) -> None:
        if message.text.startswith("/"):
            self._command(message.text)
        elif self.busy:
            self.query_one(ChatInput).load_text(message.text)  # keep what the user typed
            self._log(text("Still answering - send it when this answer is done.", "warn"))
        else:
            self._start_turn(message.text)

    def _command(self, line: str) -> None:
        name, _, arg = line.partition(" ")
        if name == "/exit":
            self.closing = True
            self.exit()
        elif name == "/clear":
            self.action_clear()
        elif name == "/sources":
            self._show_sources()
        elif name == "/search" and arg.strip():
            self._search(arg.strip())
        elif name == "/help":
            self._log(text(HELP))
        else:
            self._log(text(f"Unknown command {line!r}. {HELP}", "warn"))

    def action_clear(self) -> None:
        if self.busy:
            self._log(text("Wait for the current answer before clearing.", "warn"))
            return
        self.session.clear()
        log = self.query_one("#log", VerticalScroll)
        log.remove_children()
        log.mount(text("Conversation cleared."))

    # -- answering --------------------------------------------------------------------------------

    def _start_turn(self, question: str) -> None:
        self.busy = True
        self._log(text(f"> {question}", "question"))
        view = _TurnView(text(""), LoadingIndicator(), Markdown("", open_links=False), text(""))
        for widget in (view.rewrite, view.spinner, view.answer, view.latency):
            self._log(widget)
        self._answer(question, view)

    @work(thread=True, group="answer")
    def _answer(self, question: str, view: _TurnView) -> None:
        stream = _Stream(started=time.perf_counter())
        try:
            standalone = self.session.rewrite(question)
            if standalone:
                note = f"↳ searching for: {standalone} ({(time.perf_counter() - stream.started) * 1000:.0f} ms)"
                self._ui(view.rewrite.update, note)
            stream.started = time.perf_counter()  # latency below = retrieval + generation, like `ken ask`
            turn = self.session.ask(
                question, on_token=lambda piece: self._on_token(view, stream, piece), standalone=standalone
            )
        except _Cancelled:
            return
        except KenError as exc:
            self._ui_quiet(self._failed, view, stream.text, exc.message + (f" -> {exc.fix}" if exc.fix else ""))
            return
        except Exception as exc:  # never leave the chat stuck in "busy"
            _log.warning("chat answer failed", exc_info=True)
            self._ui_quiet(self._failed, view, stream.text, f"unexpected error: {type(exc).__name__}: {exc}")
            return
        self._ui_quiet(self._finished, turn, view, stream.first, time.perf_counter() - stream.started)

    def _on_token(self, view: _TurnView, stream: _Stream, piece: str) -> None:
        if self.closing:
            raise _Cancelled
        now = time.perf_counter()
        if stream.first is None:
            stream.first = now - stream.started
            self._ui(self._first_token, view, stream.first)
        stream.text += piece
        if now - stream.shown >= RENDER_INTERVAL_S:
            stream.shown = now
            self._ui(view.answer.update, stream.text)

    def _ui(self, fn: Callable[..., Any], *args: Any) -> None:
        """Run `fn` on the UI thread; a closing app stops the worker instead."""
        if self.closing:
            raise _Cancelled
        try:
            self.call_from_thread(fn, *args)
        except RuntimeError as exc:  # event loop already gone
            raise _Cancelled from exc

    def _ui_quiet(self, fn: Callable[..., Any], *args: Any) -> None:
        with suppress(_Cancelled):
            self._ui(fn, *args)

    def _first_token(self, view: _TurnView, seconds: float) -> None:
        if view.spinner.is_mounted:
            view.spinner.remove()
        view.latency.update(f"first token {seconds * 1000:.0f} ms")

    def _finished(self, turn: Turn, view: _TurnView, first: float | None, total: float) -> None:
        if view.spinner.is_mounted:
            view.spinner.remove()
        view.answer.update(turn.answer or "_(no answer)_")
        first_ms = f"first token {first * 1000:.0f} ms · " if first is not None else ""
        view.latency.update(f"{first_ms}total {total:.1f} s")
        lines = render_sources(turn.report)
        if lines:
            self._log(Collapsible(text("\n".join(lines)), title=f"Sources ({len(lines)})", collapsed=True))
        retrieved = render_retrieved(turn.report, turn.sources)
        if retrieved:
            title = "Also retrieved, not cited" if lines else "Retrieved context"
            self._log(Collapsible(text("\n".join(retrieved)), title=f"{title} ({len(retrieved)})", collapsed=True))
        for warning in _warnings(turn):
            self._log(text(warning, "warn"))
        self.busy = False

    def _failed(self, view: _TurnView, partial: str, detail: str) -> None:
        if view.spinner.is_mounted:
            view.spinner.remove()
        if partial:
            view.answer.update(partial)
        self._log(text(f"! {detail}", "warn"))
        self.busy = False

    # -- commands ---------------------------------------------------------------------------------

    def _show_sources(self) -> None:
        sources = self.session.last_sources
        if not sources:
            self._log(text("No sources yet - ask a question first."))
            return
        lines = "\n".join(f"[{s.number}] {s.label}" for s in sources)
        self._log(text(f"Sources of the last answer:\n{lines}"))

    @work(thread=True, group="search")
    def _search(self, query: str) -> None:
        try:
            response = self.session.search(query)
        except Exception as exc:
            _log.warning("chat search failed", exc_info=True)
            message = exc.message if isinstance(exc, KenError) else f"{type(exc).__name__}: {exc}"
            self._ui_quiet(self._log, text(f"! search failed: {message}", "warn"))
            return
        lines = [f"/search {query} - {len(response.results)} result(s)"]
        for n, r in enumerate(response.results, start=1):
            lines.append(f"{n}. {r.location}" + (f"  {r.symbol}" if r.symbol else ""))
        lines.extend(f"note: {note}" for note in response.notes)
        self._ui_quiet(self._log, text("\n".join(lines)))

    def _log(self, widget: Widget) -> None:
        log = self.query_one("#log", VerticalScroll)
        log.mount(widget)
        log.scroll_end(animate=False)


def _warnings(turn: Turn) -> list[str]:
    report = turn.report
    out = []
    if report.invalid:
        out.append("! cited sources that do not exist: " + ", ".join(f"[{n}]" for n in report.invalid))
    out.extend(f"! `{ident}` cited with [{n}] is not in that source" for n, ident in report.unverified)
    if report.uncited:
        out.append("! the answer cites no sources - treat it with care")
    return out
