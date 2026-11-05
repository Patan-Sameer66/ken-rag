"""walk(root, settings): ignore rules -> junk/size/binary filters -> parse -> SourceFile, in priority order.

Priority (spec v3 D.6): source code -> docs (prose/pdf/notebooks) -> tests/examples; newest first within each.
Nothing here raises for a single bad file: it is reported through `on_skip(rel_path, reason)` and skipped.
Skipped directories are reported once, with a trailing "/", and their contents are not visited.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from stat import S_ISREG

from ken.config import Settings
from ken.errors import ParseError
from ken.ingest import filters, parsers
from ken.ingest.git import repo_info
from ken.ingest.ignore import IgnoreRules
from ken.ingest.read import content_hash, os_path
from ken.ingest.types import Kind, SourceFile
from ken.log import get_logger

SkipHandler = Callable[[str, str], None]
TEST_DIRS = frozenset(
    {"test", "tests", "__tests__", "testing", "spec", "specs", "example", "examples", "benchmarks"}
)
_log = get_logger("ingest.walker")
_OPEN_FLAGS = (
    os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
)


@dataclass(frozen=True)
class _Candidate:
    rel_path: str
    abs_path: Path
    kind: Kind
    mtime: float


def walk(root: Path, settings: Settings, on_skip: SkipHandler | None = None) -> Iterator[SourceFile]:
    """Yield every indexable file under `root` as a SourceFile (see plans/INTERFACES.md)."""
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(str(root))
    skip = _skipper(on_skip)
    info = repo_info(root)
    rules = IgnoreRules.for_root(root, settings.ingest.extra_deny, info.toplevel if info.is_repo else None)
    candidates = sorted(_discover(root, rules, settings.ingest.max_file_bytes, skip), key=_priority)
    for candidate in candidates:
        source = _load(candidate, settings.ingest.max_file_bytes, skip)
        if source is not None:
            yield source


def scan(root: Path, settings: Settings) -> dict[str, float]:
    """`{rel_path: mtime}` of every file `walk` would consider, without reading contents (cheap staleness check).

    Same ignore/deny/junk/size rules as `walk`; files later skipped as binary/empty/generated still appear.
    """
    root = Path(root).resolve(strict=True)
    info = repo_info(root)
    rules = IgnoreRules.for_root(root, settings.ingest.extra_deny, info.toplevel if info.is_repo else None)
    skip = _skipper(None)
    return {c.rel_path: c.mtime for c in _discover(root, rules, settings.ingest.max_file_bytes, skip)}


def _skipper(on_skip: SkipHandler | None) -> SkipHandler:
    def skip(rel_path: str, reason: str) -> None:
        _log.debug("skip %s: %s", rel_path, reason)
        if on_skip is not None:
            on_skip(rel_path, reason)

    return skip


def _discover(root: Path, rules: IgnoreRules, max_bytes: int, skip: SkipHandler) -> Iterator[_Candidate]:
    stack: list[tuple[str, IgnoreRules]] = [("", rules)]
    while stack:
        rel_dir, dir_rules = stack.pop()
        try:
            with os.scandir(os_path(root / rel_dir if rel_dir else root)) as it:
                entries = sorted(it, key=lambda e: e.name)
        except OSError as exc:
            skip(rel_dir + "/", f"unreadable: {exc.strerror or exc}")
            continue
        subdirs: list[str] = []
        for entry in entries:
            rel = f"{rel_dir}/{entry.name}" if rel_dir else entry.name
            if _is_dir(entry):
                if _accept_dir(root, entry, rel, dir_rules, skip):
                    subdirs.append(rel)
                continue
            candidate = _accept_file(root, entry, rel, dir_rules, max_bytes, skip)
            if candidate is not None:
                yield candidate
        stack.extend((sub, dir_rules.enter(sub)) for sub in reversed(subdirs))


def _is_dir(entry: os.DirEntry[str]) -> bool:
    try:
        return entry.is_dir()  # follows symlinks: symlinked dirs are reported, not entered
    except OSError:
        return False


def _accept_dir(
    root: Path, entry: os.DirEntry[str], rel: str, rules: IgnoreRules, skip: SkipHandler
) -> bool:
    if rules.is_ignored(rel, is_dir=True):
        skip(rel + "/", "denied" if rules.is_denied(rel, is_dir=True) else "ignored")
        return False
    if _is_link(entry):
        skip(rel + "/", "symlink dir")
        return False
    if not _inside(root / rel, root):  # junctions / reparse points not flagged above (Python < 3.12)
        skip(rel + "/", "outside root")
        return False
    return True


def _is_link(entry: os.DirEntry[str]) -> bool:
    is_junction = getattr(entry, "is_junction", None)  # Python 3.12+
    return entry.is_symlink() or (bool(is_junction()) if is_junction is not None else False)


def _accept_file(
    root: Path, entry: os.DirEntry[str], rel: str, rules: IgnoreRules, max_bytes: int, skip: SkipHandler
) -> _Candidate | None:
    if rules.is_ignored(rel, is_dir=False):
        skip(rel, "denied" if rules.is_denied(rel, is_dir=False) else "ignored")
        return None
    abs_path = root / rel
    if _is_link(entry):  # never follow file links: in-root links could alias denied files (.env, .git/*)
        skip(rel, "symlink")
        return None
    if filters.is_junk_file(rel):
        skip(rel, "junk")
        return None
    detected = parsers.detect(rel)
    if detected is None:
        skip(rel, "unsupported")
        return None
    try:
        stat = entry.stat(follow_symlinks=False)
    except OSError as exc:
        skip(rel, f"unreadable: {exc.strerror or exc}")
        return None
    if not S_ISREG(stat.st_mode):  # FIFOs / devices would block or never end
        skip(rel, "not a regular file")
        return None
    if filters.too_large(stat.st_size, max_bytes):
        skip(rel, f"too large: {stat.st_size} bytes")
        return None
    return _Candidate(rel_path=rel, abs_path=abs_path, kind=detected[0], mtime=stat.st_mtime)


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root)
    except (OSError, ValueError):
        return False
    return True


def _priority(candidate: _Candidate) -> tuple[int, float, str]:
    return (_category(candidate), -candidate.mtime, candidate.rel_path)


def _category(candidate: _Candidate) -> int:
    path = PurePosixPath(candidate.rel_path.lower())
    stem = path.name.split(".", 1)[0]
    if any(part in TEST_DIRS for part in path.parts[:-1]) or stem.startswith("test_") or stem == "conftest":
        return 2
    if stem.endswith(("_test", "_spec")) or any(s in (".test", ".spec") for s in path.suffixes):
        return 2
    return 0 if candidate.kind == "code" else 1


def _load(candidate: _Candidate, max_bytes: int, skip: SkipHandler) -> SourceFile | None:
    rel = candidate.rel_path
    try:
        data = _read_capped(candidate.abs_path, max_bytes)
    except OSError as exc:
        skip(rel, f"unreadable: {exc.strerror or exc}")
        return None
    if data is None:
        skip(rel, "too large: grew while reading")
        return None
    if candidate.kind != "pdf" and filters.is_binary(data):
        skip(rel, "binary")
        return None
    try:
        parsed = parsers.parse(rel, data)
    except ParseError as exc:
        skip(rel, f"parse error: {exc.message}")
        return None
    except Exception as exc:  # contract: one hostile file never aborts the walk; reported, not swallowed
        _log.warning("unexpected parser failure on %s", rel, exc_info=True)
        skip(rel, f"parse error: unexpected {type(exc).__name__}")
        return None
    if not parsed.text.strip():
        skip(rel, "empty")
        return None
    if parsed.kind == "code" and filters.is_generated(parsed.text):
        skip(rel, "generated")
        return None
    return SourceFile(
        rel_path=rel,
        abs_path=candidate.abs_path,
        language=parsed.language,
        kind=parsed.kind,
        text=parsed.text,
        content_hash=content_hash(parsed.text),
        mtime=candidate.mtime,
        pages=parsed.pages,
        cells=parsed.cells,
    )


def _read_capped(path: Path, cap: int) -> bytes | None:
    """File bytes, or None if the file is larger than `cap` (re-checked here: it may have grown)."""
    fd = os.open(os_path(path), _OPEN_FLAGS)  # O_NOFOLLOW/O_NONBLOCK where available: no link/FIFO races
    with os.fdopen(fd, "rb") as fh:
        if not S_ISREG(os.fstat(fh.fileno()).st_mode):
            raise OSError(f"{path.name} is not a regular file")
        data = fh.read(cap + 1)
    return None if len(data) > cap else data
