"""`ken add` — incremental, git-aware indexing (P4a/P4b)."""

from __future__ import annotations

from pathlib import Path

import typer

from ken.cli.commands._stub import not_implemented


def add(
    path: Path = typer.Argument(Path("."), help="Folder or codebase to index."),
) -> None:
    """Index a folder (respects .gitignore and .kenignore; only changed files are re-embedded)."""
    not_implemented("add", "P4a")
