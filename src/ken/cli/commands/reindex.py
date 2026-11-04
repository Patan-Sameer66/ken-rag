"""`ken reindex` — full rebuild with atomic switch (P4b)."""

from __future__ import annotations

from ken.cli.commands._stub import not_implemented


def reindex() -> None:
    """Rebuild the whole index (needed after switching embedder). The old index serves until done."""
    not_implemented("reindex", "P4b")
