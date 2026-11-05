"""`ken chat`: full-screen Textual chat over a `ChatSession`.

Scrollback of question/answer blocks, multi-line input (Enter sends, Shift+Enter / Ctrl+N new line,
Up/Down on the first/last line walk the input history), streamed markdown (code highlighted), a
spinner until the first token plus first-token latency, the rewritten follow-up query, and collapsible
sources under each answer. Slash commands: /exit, /clear, /sources, /search <q>, /help.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import ClassVar

from textual import events, work
from textual.app import App, ComposeResult
from textual.containers import VerticalScroll
from textual.message import Message
from textual.widget import Widget
from textual.widgets import Collapsible, Footer, LoadingIndicator, Markdown, Static, TextArea

from ken.answer.citations import render_sources
from ken.errors import KenError
from ken.tui.session import ChatSession, Turn

RENDER_INTERVAL_S = 0.08  # re-render streamed markdown at most ~12x/s
HELP = (
    "Commands: /search <query> - raw retrieval results · /sources - sources of the last answer · "
    "/clear - forget the conversation · /exit - quit.  Enter sends, Shift+Enter or Ctrl+N adds a line."
)


def text(content: str, classes: str = "meta") -> Static:
    """Plain text (never parsed as markup: answers and paths contain `[...]`)."""
    return Static(content, classes=classes, markup=False)


class ChatInput(TextArea):
    """Multi-line input with send-on-Enter and shell-like history."""

    @dataclass
    class Submitted(Message):
        text: str

    def __init__(self, **kwargs: object) -> None:
        super().__init__(soft_wrap=True, show_line_numbers=False, **kwargs)  # type: ignore[arg-type]
        self.sent: list[str] = []  # submitted inputs (TextArea.history is its undo stack)
        self._position: int | None = None  # index into history while browsing

    async def _on_key(self, event: events.Key) -> None:
        if event.key == "enter":
            event.stop()
            event.prevent_default()
            value = self.text.strip()
            if value:
                self.sent.append(value)
                self._position = None
                self.clear()
                self.post_message(self.Submitted(value))
            return
        if event.key in ("shift+enter", "ctrl+n"):
            event.stop()
            event.prevent_default()
            self.insert("\n")
            return
        await super()._on_key(event)

    def action_cursor_up(self, select: bool = False) -> None:
        if self.cursor_location[0] == 0 and self.sent and not select:
            self._position = len(self.sent) - 1 if self._position is None else max(0, self._position - 1)
            self._show(self.sent[self._position])
            return
        super().action_cursor_up(select)

    def action_cursor_down(self, select: bool = False) -> None:
        last_row = self.document.line_count - 1
        if self._position is not None and self.cursor_location[0] == last_row and not select:
            self._position += 1
            if self._position >= len(self.sent):
                self._position = None
                self._show("")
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
    BINDINGS: ClassVar = [("ctrl+c", "quit", "Quit"), ("ctrl+l", "clear", "Clear")]

    def __init__(self, session: ChatSession) -> None:
        super().__init__()
        self.session = session
        self.busy = False

    def compose(self) -> ComposeResult:
        yield VerticalScroll(text(HELP), id="log")
        yield ChatInput(id="input")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one(ChatInput).focus()

    # -- input ------------------------------------------------------------------------------------

    def on_chat_input_submitted(self, message: ChatInput.Submitted) -> None:
        if message.text.startswith("/"):
            self._command(message.text)
        elif self.busy:
            self._log(text("Still answering - wait for it to finish.", "warn"))
        else:
            self._start_turn(message.text)

    def _command(self, line: str) -> None:
        name, _, arg = line.partition(" ")
        if name == "/exit":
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
        view = _TurnView(text(""), LoadingIndicator(), Markdown(""), text(""))
        for widget in (view.rewrite, view.spinner, view.answer, view.latency):
            self._log(widget)
        self._answer(question, view)

    @work(thread=True, exclusive=True, group="answer")
    def _answer(self, question: str, view: _TurnView) -> None:
        started = time.perf_counter()
        state: dict[str, float | str | None] = {"text": "", "first": None, "shown": 0.0}

        def on_token(piece: str) -> None:
            now = time.perf_counter()
            if state["first"] is None:
                state["first"] = now - started
                self.call_from_thread(self._first_token, view, now - started)
            state["text"] = f"{state['text']}{piece}"
            if now - float(state["shown"] or 0.0) >= RENDER_INTERVAL_S:
                state["shown"] = now
                self.call_from_thread(view.answer.update, str(state["text"]))

        try:
            standalone = self.session.rewrite(question)
            if standalone:
                self.call_from_thread(view.rewrite.update, f"↳ searching for: {standalone}")
            turn = self.session.ask(question, on_token=on_token, standalone=standalone)
        except KenError as exc:
            self.call_from_thread(self._failed, exc, view, str(state["text"]))
            return
        first = state["first"]
        self.call_from_thread(self._finished, turn, view, first, time.perf_counter() - started)

    def _first_token(self, view: _TurnView, seconds: float) -> None:
        if view.spinner.is_mounted:
            view.spinner.remove()
        view.latency.update(f"first token {seconds * 1000:.0f} ms")

    def _finished(self, turn: Turn, view: _TurnView, first: object, total: float) -> None:
        if view.spinner.is_mounted:
            view.spinner.remove()
        view.answer.update(turn.answer or "_(no answer)_")
        first_ms = f"first token {float(first) * 1000:.0f} ms · " if isinstance(first, float) else ""
        view.latency.update(f"{first_ms}total {total:.1f} s")
        lines = render_sources(turn.report)
        if lines:
            self._log(Collapsible(text("\n".join(lines)), title=f"Sources ({len(lines)})", collapsed=True))
        for warning in _warnings(turn):
            self._log(text(warning, "warn"))
        self.busy = False

    def _failed(self, exc: KenError, view: _TurnView, partial: str) -> None:
        if view.spinner.is_mounted:
            view.spinner.remove()
        if partial:
            view.answer.update(partial)
        detail = exc.message + (f" -> {exc.fix}" if exc.fix else "")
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
        except KenError as exc:
            self.call_from_thread(self._log, text(f"! {exc.message}", "warn"))
            return
        lines = [f"/search {query} - {len(response.results)} result(s)"]
        for n, r in enumerate(response.results, start=1):
            lines.append(f"{n}. {r.location}" + (f"  {r.symbol}" if r.symbol else ""))
        lines.extend(f"note: {note}" for note in response.notes)
        self.call_from_thread(self._log, text("\n".join(lines)))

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
