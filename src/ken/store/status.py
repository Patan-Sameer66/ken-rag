"""`ken status` data: what changed on disk since the last index, git-status style."""

from __future__ import annotations

from dataclasses import dataclass

from ken.config import Settings
from ken.ingest.git import repo_info
from ken.ingest.walker import walk
from ken.store.db import Index, expected_profile_hash
from ken.store.meta import Meta


@dataclass(frozen=True)
class StatusReport:
    meta: Meta
    files_indexed: int
    chunks: int
    new: tuple[str, ...]
    modified: tuple[str, ...]
    deleted: tuple[str, ...]
    fallback_files: tuple[str, ...]
    warnings: tuple[str, ...]
    embedder_matches: bool  # configured embedder == the one the index was built with
    embedding_pct: float
    git_head: str | None

    @property
    def clean(self) -> bool:
        return not (self.new or self.modified or self.deleted)


def compute_status(index: Index, settings: Settings) -> StatusReport:
    entries = index.files()
    seen: set[str] = set()
    new: list[str] = []
    modified: list[str] = []
    for source in walk(index.root, settings):
        seen.add(source.rel_path)
        entry = entries.get(source.rel_path)
        if entry is None:
            new.append(source.rel_path)
        elif entry.content_hash != source.content_hash:
            modified.append(source.rel_path)
    total = index.count()
    embedded = index.count("vector IS NOT NULL") if total else 0
    return StatusReport(
        meta=index.meta,
        files_indexed=len(entries),
        chunks=total,
        new=tuple(sorted(new)),
        modified=tuple(sorted(modified)),
        deleted=tuple(sorted(set(entries) - seen)),
        fallback_files=tuple(sorted(e.rel_path for e in entries.values() if e.used_fallback)),
        warnings=tuple(w for e in entries.values() for w in e.warnings),
        embedder_matches=index.meta.profile_hash == expected_profile_hash(settings, index.meta.backend),
        embedding_pct=100.0 * embedded / total if total else 100.0,
        git_head=repo_info(index.root).head,
    )
