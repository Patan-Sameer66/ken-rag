"""`ken reindex`: rebuild into a fresh index dir while the old one keeps serving, then switch atomically.

The switch is a single meta.json write (`active_index` -> new dir). A crash before it leaves the old
index live and the half-built dir is removed by the next `ken add`/`ken reindex`.
"""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

from ken.config import Settings
from ken.errors import KenError, SchemaMismatch
from ken.models.embedder import Embedder
from ken.store.db import Index, remove_stale_index_dirs, write_lock
from ken.store.indexer import AddReport, EmbedProgressFn, ProgressFn, index_folder
from ken.store.meta import Meta, read_meta


def reindex_folder(
    root: Path,
    settings: Settings,
    embedder: Embedder,
    *,
    progress: ProgressFn | None = None,
    embed_progress: EmbedProgressFn | None = None,
) -> tuple[Index, AddReport, list[str]]:
    """Returns (new live index, report, old dirs that could not be removed yet)."""
    with write_lock(root):
        previous = _previous_meta(root)
        name = f"index-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
        backend = getattr(embedder, "backend", settings.embed.backend)
        fresh = Index.create(root, settings, embedder.dim(), backend, active_index=name, activate=False)
        try:
            report = index_folder(fresh, settings, embedder, progress=progress, embed_progress=embed_progress)
            if report.pending:
                raise KenError(
                    f"Reindex stopped: {report.pending} chunks could not be embedded ({report.embedding_error}).",
                    "The previous index is still active. Fix the embedder and run `ken reindex` again.",
                )
        except BaseException:
            shutil.rmtree(fresh.directory, ignore_errors=True)
            raise
        fresh.activate(gitignore_offered=previous.gitignore_offered if previous else False)
        left = remove_stale_index_dirs(root, name)
        return fresh, report, left


def _previous_meta(root: Path) -> Meta | None:
    try:
        return read_meta(root)
    except SchemaMismatch:  # reindex is exactly how users get out of a schema mismatch
        return None
