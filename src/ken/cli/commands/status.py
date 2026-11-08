"""`ken status` — git-status-style index summary."""

from __future__ import annotations

import typer
from rich.markup import escape

from ken import log
from ken.cli.context import get_app_context
from ken.cli.format import ago, plural, short_sha
from ken.errors import NoIndex
from ken.store.db import Index
from ken.store.status import StatusReport, compute_status

MAX_LISTED = 20


def status(ctx: typer.Context) -> None:
    """Show modified / new / deleted files since last index, embedder and embedding progress."""
    app = get_app_context(ctx)
    if app.root is None:
        raise NoIndex("No ken index here or in any parent folder.")
    index = Index.open(app.root, app.settings, check_embedder=False)
    _render(compute_status(index, app.settings), app.settings.embed.model)


def _render(report: StatusReport, configured_embedder: str) -> None:
    out = log.console()
    meta = report.meta
    out.print(
        f"[bold]ken index[/] - {plural(report.files_indexed, 'file')}, {plural(report.chunks, 'chunk')}, "
        f"last indexed {ago(meta.indexed_at)} (commit {short_sha(meta.git_commit)})"
    )
    out.print(f"  embedder: {escape(meta.embedder)} ({meta.dim}d, {escape(meta.backend)})")
    if meta.reindex_required and report.embedder_matches:
        out.print("  [yellow]reindex required (embedder was switched) -> run `ken reindex`[/]")
    if not report.embedder_matches:
        out.print(f"  [yellow]configured embedder is '{escape(configured_embedder)}' -> run `ken reindex` to switch[/]")
    if report.embedding_pct < 100:
        out.print(f"  embedding: {report.embedding_pct:.0f}% done (run `ken add .` to finish)")
    if meta.git_commit and report.git_head and report.git_head != meta.git_commit:
        out.print(f"  [yellow]HEAD is now {short_sha(report.git_head)}[/]")
    if report.clean:
        out.print("[green]Index is up to date with the working tree.[/]")
    else:
        out.print("Changes since last index:")
        for label, color, paths in (
            ("modified", "yellow", report.modified),
            ("new", "green", report.new),
            ("deleted", "red", report.deleted),
        ):
            for path in paths[:MAX_LISTED]:
                out.print(f"  [{color}]{label + ':':<10}[/] {escape(path)}")
            if len(paths) > MAX_LISTED:
                out.print(f"  [{color}]… {len(paths) - MAX_LISTED} more {label}[/]")
        out.print("  [dim](run `ken add .` to update)[/]")
    if report.fallback_files:
        out.print(f"Line-window chunking (no parser): {plural(len(report.fallback_files), 'file')}")
        for path in report.fallback_files[:MAX_LISTED]:
            out.print(f"  [dim]{escape(path)}[/]")
    if report.warnings:
        out.print(f"[yellow]{plural(len(report.warnings), 'warning')}:[/]")
        for warning in report.warnings[:MAX_LISTED]:
            out.print(f"  {escape(warning)}")
