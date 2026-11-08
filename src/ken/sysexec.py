"""Find external executables (git, rg, ollama, claude) without trusting the current directory.

On Windows, `shutil.which` and CreateProcess search the CURRENT directory first unless
`NoDefaultCurrentDirectoryInExePath` is set. ken runs inside untrusted repositories (`ken mcp` is started
by an agent with the repo as cwd), so a committed `git.bat` would otherwise be executed. Every external
command ken runs is resolved here to an absolute path outside the current directory, and called by
that path.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

_WIN_NO_CWD = "NoDefaultCurrentDirectoryInExePath"


def find_executable(name: str) -> str | None:
    """Absolute path of `name` on PATH, never one found in the current working directory."""
    if sys.platform == "win32":
        os.environ[_WIN_NO_CWD] = "1"  # process-wide: also stops CreateProcess searching the cwd
    try:
        cwd = Path.cwd().resolve()
    except OSError:
        return None
    entries = [e for e in os.environ.get("PATH", "").split(os.pathsep) if e and not _is_dir(e, cwd)]
    found = shutil.which(name, path=os.pathsep.join(entries)) if entries else None  # PATH minus the cwd
    if found is None or not os.path.isabs(found) or _is_dir(os.path.dirname(found), cwd):
        return None
    return found


def _is_dir(entry: str, target: Path) -> bool:
    try:
        return Path(entry).resolve() == target
    except OSError:
        return True  # unresolvable PATH entry: never trust it
