"""Per-invocation context passed to commands via typer.Context.obj."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import typer

from ken.config import Settings


@dataclass(frozen=True)
class AppContext:
    root: Path | None
    settings: Settings


def get_app_context(ctx: typer.Context) -> AppContext:
    obj = ctx.find_root().obj
    if not isinstance(obj, AppContext):  # pragma: no cover - guarded by main_callback
        raise RuntimeError("ken CLI context not initialised")
    return obj
