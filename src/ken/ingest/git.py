"""Optional git awareness. Git is never required: every failure degrades to plain-folder mode."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from ken.log import get_logger
from ken.sysexec import find_executable

GIT_TIMEOUT_S = 5.0
# Indexed repos are untrusted: their own git config must not run hooks, pagers, fsmonitor or helpers.
_SAFE_CONFIG = (
    "-c", "core.fsmonitor=false", "-c", f"core.hooksPath={os.devnull}", "-c", "core.pager=cat",
    "-c", "protocol.ext.allow=never",
)  # fmt: skip
_DROPPED_ENV = ("GIT_DIR", "GIT_WORK_TREE", "GIT_EXTERNAL_DIFF", "GIT_CONFIG_PARAMETERS", "GIT_EXEC_PATH")
_log = get_logger("ingest.git")


def _git_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in _DROPPED_ENV}
    env.update(GIT_OPTIONAL_LOCKS="0", GIT_TERMINAL_PROMPT="0", GIT_CONFIG_NOSYSTEM="1")
    return env


@dataclass(frozen=True)
class GitInfo:
    is_repo: bool
    toplevel: Path | None
    head: str | None  # full commit sha, None when the repo has no commits


NO_GIT = GitInfo(is_repo=False, toplevel=None, head=None)


def git_executable() -> str | None:
    """Absolute path of the git binary on PATH, or None."""
    return find_executable("git")


def repo_info(path: Path) -> GitInfo:
    """Describe the git repo containing `path`; NO_GIT when git is missing or `path` is not in a repo."""
    exe = git_executable()
    if exe is None:
        return NO_GIT
    toplevel = _run(exe, path, "rev-parse", "--show-toplevel")
    if toplevel is None:
        return NO_GIT
    head = _run(exe, path, "rev-parse", "--verify", "--quiet", "HEAD")
    return GitInfo(is_repo=True, toplevel=Path(toplevel), head=head)


def _run(exe: str, cwd: Path, *args: str) -> str | None:
    """Run a read-only git command; return stripped stdout or None on any failure."""
    try:
        proc = subprocess.run(
            [exe, *_SAFE_CONFIG, "-C", str(cwd), *args],
            capture_output=True,
            encoding="utf-8",  # git prints paths as UTF-8 on every OS, not in the locale codepage
            errors="surrogateescape",
            timeout=GIT_TIMEOUT_S,
            check=False,
            stdin=subprocess.DEVNULL,
            env=_git_env(),
        )
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        _log.debug("git %s failed: %s", args[0], exc)
        return None
    out = proc.stdout.strip()
    return out if proc.returncode == 0 and out else None
