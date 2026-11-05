"""`ken clear` — delete this project's index."""

from __future__ import annotations

import shutil

import typer

from ken import log
from ken.cli.context import get_app_context
from ken.errors import KenError, NoIndex
from ken.paths import INDEX_MARKER, KEN_DIR_NAME, ken_dir
from ken.store.db import write_lock


def clear(
    ctx: typer.Context,
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation prompt."),
) -> None:
    """Remove the .ken/ index for this project."""
    app = get_app_context(ctx)
    if app.root is None:
        raise NoIndex("No ken index here or in any parent folder.")
    target = ken_dir(app.root)
    if target.name != KEN_DIR_NAME or not (target / INDEX_MARKER).is_file():  # never delete anything else
        raise KenError(f"{target} does not look like a ken index; refusing to delete it.")
    if not yes and not typer.confirm(f"Delete the ken index at {target}?", default=False):
        raise typer.Exit(code=1)
    with write_lock(app.root):  # never delete under a running writer
        (target / INDEX_MARKER).unlink()  # first: from here on the index is "not found", never half-live
    try:
        shutil.rmtree(target)
    except OSError as exc:
        fix = "The index is already disabled; close other ken processes (e.g. `ken mcp`) and delete .ken/ manually."
        raise KenError(f"Could not delete {target}: {exc}", fix) from exc
    log.console().print(f"[green]Deleted[/] {target}")
