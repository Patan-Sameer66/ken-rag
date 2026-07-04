"""GlobalRegistry — tracks every project folder ever ``ken add``-ed.

Persisted as a small JSON file at ``~/.ken/registry.json`` (or
``$KEN_GLOBAL_REGISTRY`` if set), so ``ken ask`` can fan out to every other
registered project's index in addition to the current folder's own index.

This is a "nice to have" cache for a best-effort merge feature: a missing or
corrupt registry file degrades to "no other projects known" rather than
raising, so it never blocks the user's actual query.
"""
from __future__ import annotations

import json
import os
from pathlib import Path


class GlobalRegistry:
    """JSON-file-backed registry of project roots that have been ``ken add``-ed."""

    def __init__(self, path: Path) -> None:
        self._path = path

    # ------------------------------------------------------------------
    # Factories
    # ------------------------------------------------------------------

    @classmethod
    def default_path(cls) -> Path:
        """Return the registry path: $KEN_GLOBAL_REGISTRY, else ~/.ken/registry.json."""
        env_path = os.environ.get("KEN_GLOBAL_REGISTRY")
        if env_path:
            return Path(env_path)
        return Path.home() / ".ken" / "registry.json"

    @classmethod
    def open_default(cls) -> "GlobalRegistry":
        """Return a GlobalRegistry pointed at ``default_path()``."""
        return cls(cls.default_path())

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def register(self, root: Path) -> None:
        """Idempotently add *root* (resolved, absolute) to the registry."""
        resolved = str(root.resolve())
        roots = [str(r) for r in self.list_roots()]
        if resolved in roots:
            return
        roots.append(resolved)

        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps({"roots": roots}), encoding="utf-8")

    def list_roots(self) -> list[Path]:
        """Return all registered roots, or [] if the file is missing/malformed."""
        if not self._path.exists():
            return []
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return []
        if not isinstance(data, dict):
            return []
        raw_roots = data.get("roots", [])
        if not isinstance(raw_roots, list):
            return []
        return [Path(r).resolve() for r in raw_roots]
