"""Detect MCP-capable agent clients on this machine. Detection only reads; registration is opt-in."""

from __future__ import annotations

import os
import platform
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ken.sysexec import find_executable

CLAUDE_CODE_COMMAND = ("claude", "mcp", "add", "ken", "--", "ken", "mcp")
MCP_JSON_SNIPPET = '{\n  "mcpServers": {\n    "ken": { "command": "ken", "args": ["mcp"] }\n  }\n}'

Which = Callable[[str], str | None]


@dataclass(frozen=True)
class AgentClients:
    claude_code: bool
    claude_desktop: Path | None  # config dir if present
    cursor: Path | None


def detect_clients(
    *,
    which: Which = find_executable,
    home: Path | None = None,
    system: str | None = None,
    env: dict[str, str] | None = None,
) -> AgentClients:
    home = home or Path.home()
    system = system or platform.system()
    env = dict(os.environ) if env is None else env
    return AgentClients(
        claude_code=which("claude") is not None,
        claude_desktop=_first_dir(_desktop_dirs(home, system, env)),
        cursor=_first_dir([home / ".cursor"]) or (home / ".cursor" if which("cursor") else None),
    )


def _desktop_dirs(home: Path, system: str, env: dict[str, str]) -> list[Path]:
    if system == "Windows":
        appdata = env.get("APPDATA")
        return [Path(appdata) / "Claude"] if appdata else []
    if system == "Darwin":
        return [home / "Library" / "Application Support" / "Claude"]
    return [home / ".config" / "Claude"]


def _first_dir(candidates: list[Path]) -> Path | None:
    for path in candidates:
        try:
            if path.is_dir():
                return path
        except OSError:
            continue
    return None
