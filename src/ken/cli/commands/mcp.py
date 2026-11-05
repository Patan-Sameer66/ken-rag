"""`ken mcp` — MCP stdio server for AI agents (P7). stdout is reserved for the protocol."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

from ken.errors import KenError


def mcp(
    project: Optional[Path] = typer.Option(None, "--project", help="Index root (default: nearest .ken/)."),
    auto_refresh: Optional[bool] = typer.Option(
        None, "--auto-refresh/--no-auto-refresh", help="Re-index a few stale files before searching."
    ),
) -> None:
    """Serve ken's search tools to Claude Code, Cursor, Claude Desktop and other MCP clients."""
    from ken.mcp.server import serve  # the MCP SDK is only imported for this command
    from ken.mcp.service import KenService

    start = project if project is not None else Path.cwd()
    if not start.is_dir():
        raise KenError(f"--project {start} is not a folder.", "Pass the folder that contains `.ken/`.")
    # A missing index is not fatal: the server starts and each tool call tells the agent what to do.
    serve(KenService(start, auto_refresh=auto_refresh))
