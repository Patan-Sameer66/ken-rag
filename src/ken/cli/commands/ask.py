"""`ken ask` — one-shot grounded answer with citations (P9)."""

from __future__ import annotations

import typer

from ken.cli.commands._stub import not_implemented


def ask(
    question: str = typer.Argument(..., help="Question about the indexed code or docs."),
    agentic: bool = typer.Option(True, "--agentic/--one-shot", help="Let the model search iteratively."),
) -> None:
    """Answer a question using the index and a local LLM."""
    not_implemented("ask", "P9")
