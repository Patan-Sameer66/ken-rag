"""Placeholder used by commands whose phase has not landed yet."""

from __future__ import annotations

import typer

from ken import log


def not_implemented(command: str, phase: str) -> None:
    log.console().print(f"[yellow]`ken {command}` is not implemented yet (planned in {phase}).[/]")
    raise typer.Exit(code=1)
