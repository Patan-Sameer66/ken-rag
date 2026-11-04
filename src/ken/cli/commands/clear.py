"""`ken clear` — delete this project's index (P4a)."""

from __future__ import annotations

import typer

from ken.cli.commands._stub import not_implemented


def clear(
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation prompt."),
) -> None:
    """Remove the .ken/ index for this project."""
    not_implemented("clear", "P4a")
