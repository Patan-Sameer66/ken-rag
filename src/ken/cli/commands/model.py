"""`ken model` — show / switch / pull the LLM and embedder (P10)."""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.markup import escape
from rich.prompt import Confirm

from ken import config as ken_config
from ken import log
from ken.cli.commands.setup import PROBE_TIMEOUT_S, pull_printer
from ken.cli.context import get_app_context
from ken.config import Settings, load_settings
from ken.errors import KenError
from ken.models.fastembed_embedder import onnx_cache_dir
from ken.models.ollama import OllamaClient
from ken.paths import project_config_path
from ken.setup.config_write import update_config
from ken.setup.hardware import resolve_llm_model
from ken.setup.models import has_model, pull_ollama, pull_onnx
from ken.store.db import expected_profile_hash, write_lock
from ken.store.meta import Meta, read_meta, write_meta

app = typer.Typer(help="Show, switch or pull the LLM and embedding models.", no_args_is_help=True)
BACKENDS = ("ollama", "onnx")
MAX_NAME_CHARS = 200
_PROJECT_HELP = "Write to this project's .ken/config.toml instead of the global config."


@app.command("list")
def list_models(ctx: typer.Context) -> None:
    """Show the active LLM, embedder and locally available models."""
    app_ctx = get_app_context(ctx)
    settings, out = app_ctx.settings, log.console()
    source = "config" if settings.llm.model else "hardware tier"
    try:
        llm = resolve_llm_model(settings)
    except KenError as exc:
        llm, source = "?", exc.message
    out.print(f"LLM:      [bold]{llm}[/] [dim]({source})[/]")
    out.print(f"Embedder: [bold]{settings.embed.model}[/] [dim]({settings.embed.backend})[/]")
    meta = _safe_meta(app_ctx.root)
    if meta is not None:
        flag = " [yellow]- reindex required (`ken reindex`)[/]" if needs_reindex(meta, settings) else ""
        out.print(f"Index:    built with {meta.embedder} ({meta.dim}d, {meta.backend}){flag}")
    installed = _ollama_models(settings)
    if installed is None:
        out.print("[yellow]Ollama is not reachable[/] - start it with `ollama serve` to list local models.")
    else:
        out.print("Ollama models:" + ("" if installed else " (none)"))
        for name in installed:
            active = has_model([name], llm) or has_model([name], settings.embed.model)
            out.print(f"  {'*' if active else ' '} {name}")
    cache = onnx_cache_dir()
    onnx = sorted(p.name for p in cache.iterdir() if p.is_dir()) if cache.is_dir() else []
    if onnx:
        out.print("ONNX models (fastembed cache): " + ", ".join(onnx))


@app.command("use")
def use(
    ctx: typer.Context,
    name: str = typer.Argument(..., help="Ollama LLM name, e.g. qwen2.5:3b."),
    project: bool = typer.Option(False, "--project", help=_PROJECT_HELP),
) -> None:
    """Switch the LLM used by ask/chat (no reindex needed)."""
    app_ctx = get_app_context(ctx)
    path = _config_path(app_ctx.root, project)
    update_config(path, {"llm": {"model": clean_name(name)}})
    out = log.console()
    out.print(f"LLM set to [bold]{escape(name)}[/] in {path}")
    _warn_if_overridden(app_ctx.root, lambda st: st.llm.model, clean_name(name), "llm.model")
    installed = _ollama_models(app_ctx.settings)
    if installed is not None and not has_model(installed, name):
        out.print(f"[yellow]{name} is not pulled yet[/] - run `ken model pull {name}`.")


@app.command("embedder")
def embedder(
    ctx: typer.Context,
    name: str = typer.Argument(..., help="Embedding model name."),
    backend: Optional[str] = typer.Option(None, "--backend", help="ollama | onnx (default: keep current)."),
    project: bool = typer.Option(False, "--project", help=_PROJECT_HELP),
) -> None:
    """Switch the embedding model (requires `ken reindex`)."""
    app_ctx = get_app_context(ctx)
    if backend is not None and backend not in BACKENDS:
        raise KenError(f"Unknown backend '{backend}'.", f"Use one of: {', '.join(BACKENDS)}.")
    path = _config_path(app_ctx.root, project)
    update_config(path, {"embed": {"model": clean_name(name), **({"backend": backend} if backend else {})}})
    out = log.console()
    out.print(f"Embedder set to [bold]{escape(name)}[/] in {path}")
    _warn_if_overridden(app_ctx.root, lambda st: st.embed.model, clean_name(name), "embed.model")
    if app_ctx.root is None or not mark_reindex_required(app_ctx.root):
        return
    out.print("[yellow]This project's index was built with a different embedder: `ken reindex` is required.[/]")
    if _interactive() and Confirm.ask("Reindex now?", default=False, console=out):
        from ken.cli.commands.reindex import reindex

        reindex(ctx)


@app.command("pull")
def pull(
    ctx: typer.Context,
    name: Optional[str] = typer.Argument(None, help="Model to pull (default: configured models)."),
    onnx: bool = typer.Option(False, "--onnx", help="Download an ONNX model (embedder/reranker)."),
) -> None:
    """Download a model explicitly (ken never downloads at query time)."""
    settings, out = get_app_context(ctx).settings, log.console()
    if onnx:
        target = clean_name(name) if name else _default_onnx(settings)
        out.print(f"Downloading ONNX model [bold]{target}[/] into {onnx_cache_dir()} …")
        kind = pull_onnx(target, settings)
        out.print(f"[green]✓[/] {target} ({kind}) is ready for offline use")
        return
    models = [clean_name(name)] if name else _default_pulls(settings)
    with OllamaClient.from_settings(settings.ollama) as client:
        for model in models:
            out.print(f"Pulling [bold]{model}[/] …")
            pull_ollama(client, model, pull_printer())
            out.print(f"[green]✓[/] {model}")


def mark_reindex_required(root: Path) -> bool:
    """Flag the project's index when the configured embedder differs from the one it was built with."""
    meta = read_meta(root)
    if meta is None or not needs_reindex(meta, load_settings(root)):
        return False
    with write_lock(root):
        current = read_meta(root) or meta
        write_meta(root, dataclasses.replace(current, reindex_required=True))
    return True


def needs_reindex(meta: Meta, settings: Settings) -> bool:
    if meta.reindex_required or meta.backend != settings.embed.backend:
        return True
    return meta.profile_hash != expected_profile_hash(settings, meta.backend)


def _warn_if_overridden(root: Path | None, value, wanted: str, key: str) -> None:
    """A project `.ken/config.toml` beats the global config: say so instead of a silent no-op."""
    effective = value(load_settings(root))
    if effective != wanted:
        where = project_config_path(root) if root is not None else "an environment override"
        log.console().print(
            f"[yellow]Note:[/] {key} is still [bold]{escape(str(effective))}[/] here because {where} sets it. "
            "Use --project to change it there."
        )


def clean_name(name: str) -> str:
    value = name.strip()
    if not value or len(value) > MAX_NAME_CHARS or any(c in value for c in "\n\r\t\"'\\"):
        raise KenError(f"Invalid model name {name!r}.", "Use a name like `qwen2.5:3b` or `nomic-embed-text`.")
    return value


def _interactive() -> bool:
    return sys.stdin.isatty()


def _default_onnx(settings: Settings) -> str:
    return settings.embed.model if settings.embed.backend == "onnx" else settings.search.rerank_model


def _default_pulls(settings: Settings) -> list[str]:
    models = [resolve_llm_model(settings)]
    if settings.embed.backend == "ollama":
        models.append(settings.embed.model)
    return models


def _ollama_models(settings: Settings) -> tuple[str, ...] | None:
    try:
        with OllamaClient(settings.ollama.host, PROBE_TIMEOUT_S, retries=1) as client:
            return client.list_models()
    except KenError:
        return None


def _safe_meta(root: Path | None) -> Meta | None:
    if root is None:
        return None
    try:
        return read_meta(root)
    except KenError:
        return None


def _config_path(root: Path | None, project: bool) -> Path:
    if not project:
        return ken_config.global_config_path()
    if root is None:
        raise KenError("--project needs a ken index here or in a parent folder.", "Run `ken add .` first.")
    return project_config_path(root)
