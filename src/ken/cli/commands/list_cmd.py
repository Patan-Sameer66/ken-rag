"""`ken list` — indexed files."""

from __future__ import annotations

import typer
from rich.markup import escape
from rich.table import Table

from ken import log
from ken.cli.context import get_app_context
from ken.cli.format import ago
from ken.errors import NoIndex
from ken.store.db import Index


def list_files(ctx: typer.Context) -> None:
    """List indexed files with chunk count, type and last indexed time."""
    app = get_app_context(ctx)
    if app.root is None:
        raise NoIndex("No ken index here or in any parent folder.")
    entries = Index.open(app.root, app.settings, check_embedder=False).files()
    table = Table(box=None, pad_edge=False)
    table.add_column("file")
    table.add_column("type")
    table.add_column("chunks", justify="right")
    table.add_column("indexed", justify="right")
    for entry in sorted(entries.values(), key=lambda e: e.rel_path):
        kind = f"{entry.kind}/{entry.language}" if entry.language else entry.kind
        flag = " [yellow](windowed)[/]" if entry.used_fallback else ""
        table.add_row(escape(entry.rel_path) + flag, kind, str(entry.chunk_count), ago(entry.indexed_at))
    out = log.console()
    out.print(table)
    out.print(f"[dim]{len(entries)} files, {sum(e.chunk_count for e in entries.values())} chunks[/]")
