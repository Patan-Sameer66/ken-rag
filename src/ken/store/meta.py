"""`.ken/meta.json` (index identity + active index dir) and `<index dir>/files.json` (per-file tracking).

files.json lives inside the index dir it describes, so switching `meta.active_index` (reindex) is one
atomic write and old/new tracking can never mix.
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ken.errors import KenError, SchemaMismatch
from ken.log import get_logger
from ken.paths import INDEX_MARKER, ken_dir
from ken.store.schema import SCHEMA_VERSION

FILES_NAME = "files.json"
_REPLACE_RETRIES = 10
_REPLACE_BACKOFF_S = 0.05
_log = get_logger("store.meta")
# `index` or a reindex target `index-<ts>-<pid>`: one plain folder name inside .ken/, never a path.
_ACTIVE_INDEX = re.compile(r"index[A-Za-z0-9_-]{0,64}")


@dataclass(frozen=True)
class Meta:
    schema_version: int
    embedder: str
    backend: str
    profile_hash: str
    dim: int
    active_index: str
    embedding_complete: bool
    created_at: float
    indexed_at: float | None = None
    git_commit: str | None = None
    ken_version: str = ""
    gitignore_offered: bool = False
    reindex_required: bool = False  # set by `ken model embedder`; a fresh index (reindex) starts False


@dataclass(frozen=True)
class FileEntry:
    rel_path: str
    content_hash: str
    mtime: float
    kind: str
    language: str | None
    chunk_ids: tuple[str, ...]
    used_fallback: bool
    warnings: tuple[str, ...]
    indexed_at: float

    @property
    def chunk_count(self) -> int:
        return len(self.chunk_ids)


def meta_path(root: Path) -> Path:
    return ken_dir(root) / INDEX_MARKER


def read_meta(root: Path) -> Meta | None:
    raw = _read_json(meta_path(root))
    if raw is None:
        return None
    if raw.get("schema_version") != SCHEMA_VERSION:
        raise SchemaMismatch(
            f"Index schema v{raw.get('schema_version')} found; this ken uses v{SCHEMA_VERSION}."
        )
    if not _ACTIVE_INDEX.fullmatch(str(raw.get("active_index", ""))):  # a cloned .ken/ could say "../.."
        raise SchemaMismatch(f"Index metadata names an invalid index folder {raw.get('active_index')!r}.")
    known = {f.name for f in dataclasses.fields(Meta)}
    try:
        return Meta(**{k: v for k, v in raw.items() if k in known})
    except TypeError as exc:
        raise SchemaMismatch(f"Index metadata is incomplete: {exc}") from exc


def write_meta(root: Path, meta: Meta) -> None:
    write_json_atomic(meta_path(root), dataclasses.asdict(meta))


def read_files(index_dir: Path) -> dict[str, FileEntry]:
    try:
        raw = _read_json(index_dir / FILES_NAME) or {}
    except SchemaMismatch as exc:  # recoverable: all rows become orphans and every file is re-indexed
        _log.warning("%s; rebuilding file tracking", exc)
        raw = {}
    entries: dict[str, FileEntry] = {}
    for rel_path, data in raw.get("files", {}).items():
        try:
            entries[rel_path] = FileEntry(
                **{**data, "chunk_ids": tuple(data["chunk_ids"]), "warnings": tuple(data.get("warnings", ()))}
            )
        except (TypeError, KeyError):
            continue  # unreadable entry -> file is simply re-indexed
    return entries


def write_files(index_dir: Path, entries: Mapping[str, FileEntry]) -> None:
    payload = {"version": 1, "files": {k: dataclasses.asdict(v) for k, v in sorted(entries.items())}}
    write_json_atomic(index_dir / FILES_NAME, payload)


def write_json_atomic(path: Path, data: Any) -> None:
    """tmp file + os.replace; retries because Windows refuses to replace a file a reader has open."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tmp.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps(data, indent=1, ensure_ascii=False))
            handle.flush()
            os.fsync(handle.fileno())  # never leave a truncated file behind on power loss
        _replace_with_retries(tmp, path)
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        raise KenError(f"Could not write {path}: {exc}", "Check free disk space and permissions.") from exc


def _replace_with_retries(tmp: Path, path: Path) -> None:
    """Windows refuses to replace a file another process has open; that is usually momentary."""
    for attempt in range(_REPLACE_RETRIES):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == _REPLACE_RETRIES - 1:
                raise
            time.sleep(_REPLACE_BACKOFF_S * (attempt + 1))


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise KenError(f"Cannot read {path}: {exc}") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SchemaMismatch(f"{path.name} is corrupt ({exc}).") from exc
    return data if isinstance(data, dict) else None
