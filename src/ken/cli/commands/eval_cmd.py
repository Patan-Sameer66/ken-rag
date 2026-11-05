"""`ken eval` — retrieval eval harness (dev-only, hidden from --help)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import typer
from rich.markdown import Markdown

from ken import log
from ken.cli.context import get_app_context
from ken.config import load_settings
from ken.errors import KenError
from ken.eval.dataset import load_dataset
from ken.eval.report import to_markdown, write_report
from ken.eval.runner import MODES, EvalConfig, run_eval


def eval_dataset(
    ctx: typer.Context,
    dataset: Path = typer.Argument(..., help="Eval dataset YAML."),
    embedders: Optional[str] = typer.Option(None, help="Comma-separated embedders (default: configured one)."),
    modes: str = typer.Option(",".join(MODES), help="Comma-separated: hybrid, vector, fts, grep."),
    chunking: str = typer.Option("treesitter", help="Comma-separated: treesitter, window."),
    headers: str = typer.Option("on", help="Comma-separated: on, off (contextual chunk headers)."),
    rerank: str = typer.Option("off", help="Comma-separated: on, off (cross-encoder rerank; hybrid only)."),
    out: Path = typer.Option(Path("eval/results"), help="Where to write the markdown + JSON results."),
) -> None:
    """Run the retrieval eval and write a results table."""
    get_app_context(ctx)
    settings = load_settings(None)
    configs = build_configs(
        embedders.split(",") if embedders else [settings.embed.model],
        _split(modes, MODES),
        _split(chunking, ("treesitter", "window")),
        [h == "on" for h in _split(headers, ("on", "off"))],
        [v == "on" for v in _split(rerank, ("on", "off"))],
    )
    out_console = log.console()
    run = run_eval(load_dataset(dataset), settings, configs, progress=lambda m: out_console.print(f"[dim]{m}[/]"))
    md, raw = write_report(run, out, time.strftime("%Y%m%d-%H%M%S"))
    out_console.print(Markdown(to_markdown(run)))
    out_console.print(f"[green]Wrote[/] {md} and {raw}")


def build_configs(
    embedders: list[str],
    modes: list[str],
    chunking: list[str],
    headers: list[bool],
    rerank: list[bool] | None = None,
) -> list[EvalConfig]:
    configs = []
    for mode in modes:
        if mode == "grep":
            configs.append(EvalConfig(embedder="-", mode="grep"))
            continue
        for embedder in embedders:
            for strategy in chunking:
                for use_headers in headers:
                    for rr in (rerank or [False]) if mode == "hybrid" else [False]:
                        configs.append(EvalConfig(embedder.strip(), mode, strategy, use_headers, rr))
    return configs


def _split(value: str, allowed: tuple[str, ...]) -> list[str]:
    items = [v.strip() for v in value.split(",") if v.strip()]
    bad = [v for v in items if v not in allowed]
    if bad or not items:
        raise KenError(f"Invalid value(s) {bad or value!r}.", f"Use a comma-separated subset of: {', '.join(allowed)}.")
    return items
