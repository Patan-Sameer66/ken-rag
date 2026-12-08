"""`ken ask` — grounded answer with citations from a local LLM (P9). Agentic by default, one-shot fallback."""

from __future__ import annotations

import time
from collections.abc import Iterable

import typer
from rich.live import Live
from rich.markdown import Markdown
from rich.markup import escape

from ken import log
from ken.answer.agent import run_agent, supports_tools
from ken.answer.citations import CitationReport, Source, check, render_retrieved, render_sources
from ken.answer.oneshot import prepare, stream_answer
from ken.cli.context import get_app_context
from ken.config import Settings
from ken.errors import KenError, NoIndex
from ken.models.embedder import Embedder, create_embedder
from ken.models.llm import GenOptions, LLMBackend, ToolCall, create_llm
from ken.store.db import Index

LIVE_REFRESH_PER_S = 8


def ask(
    ctx: typer.Context,
    question: str = typer.Argument(..., help="Question about the indexed code or docs."),
    agentic: bool = typer.Option(True, "--agentic/--one-shot", help="Let the model search iteratively."),
) -> None:
    """Answer a question using the index and a local LLM."""
    app = get_app_context(ctx)
    if app.root is None:
        raise NoIndex("No ken index here or in any parent folder.")
    if not question.strip():
        raise KenError("Empty question.", 'Ask something, e.g. ken ask "how are config files merged?"')
    settings = app.settings
    index = Index.open(app.root, settings)
    embedder = create_embedder(settings)
    try:
        llm = create_llm(settings)
        try:
            text, sources = answer(index, embedder, llm, settings, question.strip(), agentic=agentic)
        finally:
            llm.close()
    finally:
        getattr(embedder, "close", lambda: None)()
    render_citations(check(text, sources), sources)


def answer(
    index: Index, embedder: Embedder | None, llm: LLMBackend, settings: Settings, question: str, *, agentic: bool
) -> tuple[str, tuple[Source, ...]]:
    """Print the answer as it arrives; return (answer text, sources it may cite)."""
    out = log.console()
    if agentic and supports_tools(llm):
        outcome = run_agent(index, embedder, llm, settings, question, on_step=_show_step)
        if outcome.capped:
            out.print("[dim]step limit reached; answering from what was found[/]")
        if outcome.answer is not None:
            out.print(Markdown(outcome.answer))
            return outcome.answer, outcome.sources
        options = GenOptions(num_ctx=outcome.num_ctx, max_tokens=settings.llm.answer_reserve_tokens)
        return stream_markdown(llm.stream(outcome.final_messages or (), options)), outcome.sources
    if agentic:
        out.print("[dim]this model has no tool calling; using one-shot retrieval[/]")
    prepared = prepare(index, embedder, llm, settings, question)
    for note in prepared.notes:
        out.print(f"[dim]note: {escape(note)}[/]")
    return stream_markdown(stream_answer(llm, prepared, settings)), prepared.sources


def stream_markdown(tokens: Iterable[str]) -> str:
    """Live preview while tokens arrive (throttled, transient), then the final Markdown printed once.

    If the stream fails midway, the partial answer is still printed before the error propagates.
    """
    out = log.console()
    started = time.perf_counter()
    first: float | None = None
    text, shown_at = "", 0.0
    try:
        with Live(Markdown(""), console=out, transient=True, vertical_overflow="crop") as live:
            for piece in tokens:
                now = time.perf_counter()
                if first is None:
                    first = now - started
                text += piece
                if now - shown_at >= 1 / LIVE_REFRESH_PER_S:  # re-render markdown at most N times/s
                    live.update(Markdown(text))
                    shown_at = now
    except KenError:
        if text:
            out.print(Markdown(text))
            out.print("[yellow]! the answer was interrupted[/]")
        raise
    out.print(Markdown(text))
    if first is not None:
        out.print(f"[dim]first token {first * 1000:.0f} ms · total {time.perf_counter() - started:.1f} s[/]")
    return text


def render_citations(report: CitationReport, sources: tuple[Source, ...] = ()) -> None:
    out = log.console()
    lines = render_sources(report)
    if lines:
        out.print("\n[bold]Sources[/]")
        for line in lines:
            out.print(f"  {escape(line)}", highlight=False)
    retrieved = render_retrieved(report, sources)
    if retrieved:
        out.print("\n[bold]Also retrieved (not cited)[/]" if lines else "\n[bold]Retrieved context[/]")
        for line in retrieved:
            out.print(f"  [dim]{escape(line)}[/]", highlight=False)
    if report.invalid:
        missing = escape(", ".join(f"[{n}]" for n in report.invalid))
        out.print(f"[yellow]! cited sources that do not exist: {missing}[/]")
    for number, ident in report.unverified:
        out.print(f"[yellow]! `{escape(ident)}` cited with \\[{number}] is not in that source - check it[/]")
    if report.uncited:
        out.print("[yellow]! the answer cites no sources - treat it with care[/]")


def _show_step(step: int, call: ToolCall) -> None:
    args = ", ".join(f"{k}={v!r}" for k, v in call.arguments.items() if not str(k).startswith("_"))
    log.console().print(f"[dim]  {step}. {escape(call.name)}({escape(args[:120])})[/]")
