"""`ken model` — show / switch / pull the LLM and embedder (P10)."""

from __future__ import annotations

from typing import Optional

import typer

from ken.cli.commands._stub import not_implemented

app = typer.Typer(help="Show, switch or pull the LLM and embedding models.", no_args_is_help=True)


@app.command("list")
def list_models() -> None:
    """Show the active LLM, embedder and locally available models."""
    not_implemented("model list", "P10")


@app.command("use")
def use(name: str = typer.Argument(..., help="Ollama LLM name, e.g. qwen2.5:3b.")) -> None:
    """Switch the LLM used by ask/chat (no reindex needed)."""
    not_implemented("model use", "P10")


@app.command("embedder")
def embedder(name: str = typer.Argument(..., help="Embedding model name.")) -> None:
    """Switch the embedding model (requires `ken reindex`)."""
    not_implemented("model embedder", "P10")


@app.command("pull")
def pull(
    name: Optional[str] = typer.Argument(None, help="Model to pull (default: configured models)."),
    onnx: bool = typer.Option(False, "--onnx", help="Download an ONNX model (embedder/reranker)."),
) -> None:
    """Download a model explicitly (ken never downloads at query time)."""
    not_implemented("model pull", "P10")
