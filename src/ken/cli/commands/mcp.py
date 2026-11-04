"""`ken mcp` — MCP stdio server for AI agents (P7). stdout is reserved for the protocol."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

from ken.cli.commands._stub import not_implemented


def mcp(
    project: Optional[Path] = typer.Option(None, "--project", help="Index root (default: nearest .ken/)."),
    auto_refresh: Optional[bool] = typer.Option(
        None, "--auto-refresh/--no-auto-refresh", help="Re-index a few stale files before searching."
    ),
) -> None:
    """Serve ken's search tools to Claude Code, Cursor, Claude Desktop and other MCP clients."""
    not_implemented("mcp", "P7")
