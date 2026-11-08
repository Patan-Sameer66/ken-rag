"""`ken search` — hybrid retrieval, no LLM. The hero command: fast, cited, scriptable (`--json`)."""

from __future__ import annotations

import json
from typing import Optional

import typer
from rich.markup import escape
from rich.syntax import Syntax
from rich.text import Text

from ken import log
from ken.cli.context import get_app_context
from ken.errors import KenError, NoIndex
from ken.models.embedder import create_embedder
from ken.search.hybrid import search as hybrid_search
from ken.search.types import SearchFilters, SearchResponse, SearchResult
from ken.store.db import Index

SYMBOL_TYPES = ("function", "method", "class", "module", "doc")
MAX_K = 50
_LEXERS = {"tsx": "tsx", "markdown": "markdown", "text": "text", "make": "make", "dockerfile": "docker"}


def search(
    ctx: typer.Context,
    query: str = typer.Argument(..., help="What you are looking for, in words or by name."),
    k: Optional[int] = typer.Option(None, "-k", help="Number of results (default from config)."),
    lang: Optional[str] = typer.Option(None, "--lang", help="Only this language, e.g. python."),
    path: Optional[str] = typer.Option(None, "--path", help="Only paths under this folder or matching this glob."),
    symbol_type: Optional[str] = typer.Option(None, "--type", help="function | method | class | module | doc"),
    explain: bool = typer.Option(False, "--explain", help="Show ranking details per result."),
    as_json: bool = typer.Option(False, "--json", help="Machine-readable output."),
    rerank: Optional[bool] = typer.Option(None, "--rerank/--no-rerank", help="Rerank results."),
    lines: int = typer.Option(8, "--lines", "-n", help="Snippet lines shown per result (0 = locations only)."),
) -> None:
    """Search the index by meaning and exact name. Fast, cited, no LLM."""
    app = get_app_context(ctx)
    if app.root is None:
        raise NoIndex("No ken index here or in any parent folder.")
    if symbol_type and symbol_type.lower() not in SYMBOL_TYPES:
        raise KenError(f"Unknown --type '{symbol_type}'.", f"Use one of: {', '.join(SYMBOL_TYPES)}.")
    settings = app.settings
    count = min(MAX_K, max(1, k or settings.search.k))
    index = Index.open(app.root, settings)
    embedder = create_embedder(settings)
    try:
        response = hybrid_search(
            index,
            embedder,
            query,
            k=count,
            filters=SearchFilters(lang=lang, path_glob=path, symbol_type=symbol_type),
            explain=explain,
            rerank=rerank,
            config=settings.search,
            snippet_lines=settings.mcp.snippet_max_lines if as_json else max(lines, 1),
            snippet_chars=settings.mcp.snippet_max_chars,
        )
    finally:
        getattr(embedder, "close", lambda: None)()
    if as_json:
        typer.echo(json.dumps(response.to_json(), indent=2, ensure_ascii=False))
        return
    _render(response, lines, explain)


def _render(response: SearchResponse, lines: int, explain: bool) -> None:
    out = log.console()
    if not response.results:
        out.print(f"[yellow]No results for[/] {escape(repr(response.query))}.")
    for number, result in enumerate(response.results, start=1):
        out.print(_header(number, result))
        if explain and result.explain is not None:
            out.print(Text("   " + _explain_line(result), style="dim"))
        if lines > 0:
            out.print(_snippet(result, lines))
    for note in response.notes:
        out.print(f"[dim]note: {escape(note)}[/]")


def _header(number: int, result: SearchResult) -> Text:
    text = Text(f"{number:>2}  ", style="bold")
    text.append(result.location, style="bold cyan")
    if result.symbol:
        text.append(f"  {result.symbol}", style="bold")
        text.append(f" ({result.symbol_type})", style="dim")
    elif result.symbol_type == "module":
        text.append("  module header", style="dim")
    text.append(f"  {result.score:.4f}", style="dim")
    return text


def _explain_line(result: SearchResult) -> str:
    info = result.explain
    assert info is not None
    vector = f"vector #{info.vector_rank}" if info.vector_rank else "vector -"
    keyword = f"keyword #{info.fts_rank}" if info.fts_rank else "keyword -"
    boosts = f" · {', '.join(info.boosts)}" if info.boosts else ""
    return f"{vector} · {keyword} · fused {info.fused:.4f}{boosts}"


def _snippet(result: SearchResult, lines: int) -> Syntax:
    shown = "\n".join(result.snippet.split("\n")[:lines])
    lexer = _LEXERS.get(result.language or "", result.language or "text")
    return Syntax(shown, lexer, line_numbers=result.page is None, start_line=result.line_start, word_wrap=True)
