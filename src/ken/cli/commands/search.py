"""`ken search` — hybrid retrieval, no LLM (P5)."""

from __future__ import annotations

from typing import Optional

import typer

from ken.cli.commands._stub import not_implemented


def search(
    query: str = typer.Argument(..., help="What you are looking for, in words or by name."),
    k: Optional[int] = typer.Option(None, "-k", help="Number of results (default from config)."),
    lang: Optional[str] = typer.Option(None, "--lang", help="Only this language, e.g. python."),
    path: Optional[str] = typer.Option(None, "--path", help="Only paths matching this glob."),
    symbol_type: Optional[str] = typer.Option(
        None, "--type", help="function | class | method | doc"
    ),
    explain: bool = typer.Option(False, "--explain", help="Show ranking details per result."),
    as_json: bool = typer.Option(False, "--json", help="Machine-readable output."),
    rerank: Optional[bool] = typer.Option(None, "--rerank/--no-rerank", help="Rerank results."),
) -> None:
    """Search the index by meaning and exact name. Fast, cited, no LLM."""
    not_implemented("search", "P5")
