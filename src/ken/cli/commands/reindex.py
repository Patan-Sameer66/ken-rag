"""`ken reindex` — full rebuild with atomic switch."""

from __future__ import annotations

import typer

from ken import log
from ken.cli.commands.add import embedding_session, print_report, progress_ui
from ken.cli.context import get_app_context
from ken.config import load_settings
from ken.errors import NoIndex
from ken.store.reindex import reindex_folder


def reindex(ctx: typer.Context) -> None:
    """Rebuild the whole index (needed after switching embedder). The old index serves until done."""
    app = get_app_context(ctx)
    if app.root is None:
        raise NoIndex("No ken index here or in any parent folder.", "Run `ken add .` first.")
    root = app.root
    settings = load_settings(root)
    out = log.console()
    out.print(f"Rebuilding the index for {root} with embedder [bold]{settings.embed.model}[/] …")
    with embedding_session(root, settings) as embedder, progress_ui() as (on_file, on_embed, _):
        _, report, left = reindex_folder(root, settings, embedder, progress=on_file, embed_progress=on_embed)
    print_report(report, embedder)
    if left:
        out.print(f"[yellow]Old index dirs still in use ({', '.join(left)}); they are removed on the next add.[/]")
