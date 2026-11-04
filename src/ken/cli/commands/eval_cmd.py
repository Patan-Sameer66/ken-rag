"""`ken eval` — retrieval eval harness, dev-only (P6a)."""

from __future__ import annotations

from pathlib import Path

import typer

from ken.cli.commands._stub import not_implemented


def eval_dataset(
    dataset: Path = typer.Argument(..., help="Eval dataset YAML."),
) -> None:
    """Run the retrieval eval and write a results table."""
    not_implemented("eval", "P6a")
