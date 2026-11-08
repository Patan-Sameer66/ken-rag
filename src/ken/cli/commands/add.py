"""`ken add` — incremental, git-aware, progressive indexing."""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import typer
from rich.markup import escape
from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

from ken import log
from ken.cli.format import plural
from ken.config import Settings, load_settings
from ken.errors import KenError
from ken.ingest.git import repo_info
from ken.models.cache import CachedEmbedder, EmbeddingCache
from ken.models.embedder import create_embedder
from ken.paths import find_project_root
from ken.store.db import Index
from ken.store.indexer import AddReport, add_folder

MAX_LISTED = 10


def add(
    path: Path = typer.Argument(Path("."), help="Folder or codebase to index."),
) -> None:
    """Index a folder (respects .gitignore and .kenignore; only changed files are re-embedded)."""
    target = path.resolve()
    if not target.is_dir():
        raise KenError(f"{path} is not a directory.", "Pass a folder, e.g. `ken add .`.")
    existing = find_project_root(target)
    root = existing or target
    if existing is not None and existing != target:
        log.console().print(f"[yellow]{target} is inside the index at {existing}; updating that index.[/]")
    settings = load_settings(root)
    with embedding_session(root, settings) as embedder, progress_ui() as (on_file, on_embed, pause):

        def before(index: Index) -> None:
            with pause():  # the .gitignore prompt needs a clean terminal
                _offer_gitignore(index)

        _, report = add_folder(
            root, settings, embedder, progress=on_file, embed_progress=on_embed, before_index=before
        )
    print_report(report, embedder)


@contextmanager
def embedding_session(root: Path, settings: Settings) -> Iterator[CachedEmbedder]:
    """Configured embedder wrapped in the project's embedding cache; closed on exit."""
    with EmbeddingCache.for_project(root) as cache:
        inner = create_embedder(settings)
        try:
            yield CachedEmbedder(inner, cache)
        finally:
            getattr(inner, "close", lambda: None)()


@contextmanager
def progress_ui() -> Iterator[tuple[Callable[[str, str], None], Callable[[int, int], None], Callable]]:
    """(per-file callback, embedding callback, pause context) driving one transient Rich display."""
    columns = (
        SpinnerColumn(),
        TextColumn("{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
    )
    with Progress(*columns, console=log.console(), transient=True) as progress:
        scan = progress.add_task("Scanning…", total=None)
        embed = progress.add_task("Embedding", total=None, visible=False)
        seen = {"n": 0}

        def on_file(rel_path: str, status: str) -> None:
            seen["n"] += 1
            progress.update(scan, description=f"[{seen['n']}] {status}: {rel_path}")

        def on_embed(done: int, total: int) -> None:
            progress.update(scan, visible=False)
            progress.update(embed, visible=True, completed=done, total=total)

        @contextmanager
        def pause() -> Iterator[None]:
            progress.stop()
            try:
                yield
            finally:
                progress.start()

        yield on_file, on_embed, pause


def print_report(report: AddReport, embedder: CachedEmbedder) -> None:
    out = log.console()
    changed = len(report.added) + len(report.modified)
    out.print(
        f"[bold green]Indexed[/] {plural(changed, 'file')} "
        f"({len(report.added)} new, {len(report.modified)} modified, {len(report.deleted)} deleted, "
        f"{report.unchanged} unchanged) -> {plural(report.chunks_written, 'chunk')} in {report.seconds:.1f}s"
        f"  [dim](embedded {embedder.misses}, reused {embedder.hits} from cache)[/]"
    )
    if report.pending:
        out.print(
            f"[yellow]{plural(report.pending, 'chunk')} not embedded yet[/] ({report.embedding_error}). "
            "Keyword search works now; run `ken add .` again to finish semantic search."
        )
    if report.fallback_files:
        windowed = plural(len(report.fallback_files), "file")
        out.print(f"[yellow]{windowed} used line-window chunking[/] (see `ken status`)")
    for warning in report.warnings[:MAX_LISTED]:
        out.print(f"[yellow]warning:[/] {escape(warning)}")
    if len(report.warnings) > MAX_LISTED:
        out.print(f"[yellow]… {len(report.warnings) - MAX_LISTED} more warnings in `ken status`[/]")
    if changed == 0 and not report.deleted and not report.embedded:
        out.print("[dim]Index is up to date.[/]")
    out.print('Try: ken search "what you are looking for"')


def _offer_gitignore(index: Index) -> None:
    """Ask once (interactive only) to add `.ken/` to the repo's .gitignore."""
    if index.meta.gitignore_offered or not sys.stdin.isatty():
        return
    if not repo_info(index.root).is_repo:
        return
    gitignore = index.root / ".gitignore"
    existing = gitignore.read_text(encoding="utf-8", errors="replace") if gitignore.is_file() else ""
    if any(line.strip().rstrip("/") in (".ken", "/.ken") for line in existing.splitlines()):
        index.update_meta(gitignore_offered=True)
        return
    if typer.confirm("Add .ken/ to this repo's .gitignore?", default=True):
        prefix = "" if not existing or existing.endswith("\n") else "\n"
        with gitignore.open("a", encoding="utf-8") as handle:
            handle.write(f"{prefix}# ken-rag index\n.ken/\n")
    index.update_meta(gitignore_offered=True)
