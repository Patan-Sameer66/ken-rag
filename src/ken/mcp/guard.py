"""Serve-time safety net: never hand an agent a chunk that indexing would refuse today.

The index was filtered when it was built, but rules change (`.gitignore`, `.kenignore`, `extra_deny`)
and an old index may predate a fix. Every result is re-checked against the current ignore/deny rules
and its snippet re-scanned for secrets before it leaves the server.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ken.config import Settings
from ken.ingest.git import repo_info
from ken.ingest.ignore import IgnoreRules
from ken.ingest.secrets import scan_secrets
from ken.search.types import SearchResult


@dataclass
class ServeGuard:
    rules: IgnoreRules
    _dirs: dict[str, IgnoreRules | None] = field(default_factory=dict)  # rel_dir -> rules, None = ignored

    @classmethod
    def for_root(cls, root: Path, settings: Settings) -> ServeGuard:
        info = repo_info(root)
        toplevel = info.toplevel if info.is_repo else None
        return cls(IgnoreRules.for_root(root, settings.ingest.extra_deny, toplevel))

    def path_allowed(self, rel_path: str) -> bool:
        if not rel_path or rel_path.startswith("/") or ".." in rel_path.split("/"):
            return False
        directory, _, _ = rel_path.rpartition("/")
        rules = self._rules_for(directory)
        return rules is not None and not rules.is_ignored(rel_path, is_dir=False)

    def allowed(self, result: SearchResult) -> bool:
        return self.path_allowed(result.rel_path) and not scan_secrets(result.snippet)

    def filter(self, results: Sequence[SearchResult]) -> tuple[tuple[SearchResult, ...], int]:
        """(kept results, number withheld)."""
        kept = tuple(r for r in results if self.allowed(r))
        return kept, len(results) - len(kept)

    def _rules_for(self, rel_dir: str) -> IgnoreRules | None:
        if rel_dir in self._dirs:
            return self._dirs[rel_dir]
        if not rel_dir:
            rules: IgnoreRules | None = self.rules
        else:
            parent, _, _ = rel_dir.rpartition("/")
            parent_rules = self._rules_for(parent)
            if parent_rules is None or parent_rules.is_ignored(rel_dir, is_dir=True):
                rules = None
            else:
                rules = parent_rules.enter(rel_dir)
        self._dirs[rel_dir] = rules
        return rules
