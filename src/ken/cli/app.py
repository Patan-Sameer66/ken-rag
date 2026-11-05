"""Typer entry point. Each command lives in its own module under ken.cli.commands."""

from __future__ import annotations

import sys
from pathlib import Path

import typer

from ken import __version__, log
from ken import config as ken_config
from ken.cli.commands import (
    add,
    ask,
    chat,
    clear,
    eval_cmd,
    list_cmd,
    mcp,
    model,
    reindex,
    search,
    setup,
    status,
)
from ken.cli.context import AppContext
from ken.config import load_settings
from ken.errors import KenError
from ken.paths import find_project_root

app = typer.Typer(
    name="ken",
    help=(
        "Semantic code search that lives in your terminal — and in your AI agent. "
        "Local, private, zero setup."
    ),
    add_completion=False,
    pretty_exceptions_enable=False,
)

app.command("setup")(setup.setup)
app.command("add")(add.add)
app.command("search")(search.search)
app.command("ask")(ask.ask)
app.command("chat")(chat.chat)
app.command("mcp")(mcp.mcp)
app.command("status")(status.status)
app.command("list")(list_cmd.list_files)
app.add_typer(model.app, name="model")
app.command("reindex")(reindex.reindex)
app.command("clear")(clear.clear)
app.command("eval", hidden=True)(eval_cmd.eval_dataset)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"ken {__version__}")
        raise typer.Exit()


@app.callback(invoke_without_command=True)
def main_callback(
    ctx: typer.Context,
    debug: bool = typer.Option(False, "--debug", help="Write a debug log to .ken/debug.log."),
    debug_queries: bool = typer.Option(
        False, "--debug-queries", help="Also log query text (requires --debug)."
    ),
    version: bool = typer.Option(
        False, "--version", callback=_version_callback, is_eager=True, help="Show version and exit."
    ),
) -> None:
    root = find_project_root(Path.cwd())
    settings = load_settings(root)
    log.configure(
        debug=debug or settings.debug,
        debug_queries=debug_queries or settings.debug_queries,
        project_root=root,
        stdout_safe=ctx.invoked_subcommand == "mcp",
    )
    ctx.obj = AppContext(root=root, settings=settings)
    if ctx.invoked_subcommand is None:
        if not ken_config.global_config_path().exists() and sys.stdin.isatty():
            setup.run_wizard(settings)  # first run: onboarding instead of a help screen
            return
        typer.echo(ctx.get_help())


def _force_utf8_streams() -> None:
    """Windows consoles/pipes default to cp1252; ken output (and MCP stdio) is UTF-8."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None and (stream.encoding or "").lower() != "utf-8":
            reconfigure(encoding="utf-8", errors="replace")


def main() -> None:
    _force_utf8_streams()
    try:
        app()
    except KenError as exc:
        out = log.console()
        out.print(f"[bold red]error:[/] {exc.message}")
        if exc.fix:
            out.print(f"  [yellow]→[/] {exc.fix}")
        raise SystemExit(1) from None
