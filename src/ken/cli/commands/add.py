"""`ken add` — incremental, git-aware indexing."""

from __future__ import annotations

import sys
from pathlib import Path

import typer
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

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
    out = log.console()
    existing = find_project_root(target)
    root = existing or target
    if existing is not None and existing != target:
        out.print(f"[yellow]{target} is inside the index at {existing}; updating that index.[/]")
    settings = load_settings(root)
    with EmbeddingCache.for_project(root) as cache:
        inner = create_embedder(settings)
        try:
            embedder = CachedEmbedder(inner, cache)
            report = _run_with_progress(root, settings, embedder)
        finally:
            getattr(inner, "close", lambda: None)()
    _print_report(report, embedder)


def _run_with_progress(root: Path, settings: Settings, embedder: CachedEmbedder) -> AddReport:
    counts = {"seen": 0}
    columns = (SpinnerColumn(), TextColumn("{task.description}"), TimeElapsedColumn())
    with Progress(*columns, console=log.console(), transient=True) as progress:
        task = progress.add_task("Scanning…", total=None)

        def on_file(rel_path: str, status: str) -> None:
            counts["seen"] += 1
            progress.update(task, description=f"[{counts['seen']}] {status}: {rel_path}")

        def before(index: Index) -> None:
            progress.stop()  # the .gitignore prompt needs a clean terminal
            _offer_gitignore(index)
            progress.start()

        _, report = add_folder(root, settings, embedder, progress=on_file, before_index=before)
        return report


def _print_report(report: AddReport, embedder: CachedEmbedder) -> None:
    out = log.console()
    changed = len(report.added) + len(report.modified)
    out.print(
        f"[bold green]Indexed[/] {plural(changed, 'file')} "
        f"({len(report.added)} new, {len(report.modified)} modified, {len(report.deleted)} deleted, "
        f"{report.unchanged} unchanged) -> {plural(report.chunks_written, 'chunk')} in {report.seconds:.1f}s"
        f"  [dim](embedded {embedder.misses}, reused {embedder.hits} from cache)[/]"
    )
    if report.fallback_files:
        windowed = plural(len(report.fallback_files), "file")
        out.print(f"[yellow]{windowed} used line-window chunking[/] (see `ken status`)")
    for warning in report.warnings[:MAX_LISTED]:
        out.print(f"[yellow]warning:[/] {warning}")
    if len(report.warnings) > MAX_LISTED:
        out.print(f"[yellow]… {len(report.warnings) - MAX_LISTED} more warnings in `ken status`[/]")
    if changed == 0 and not report.deleted:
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
