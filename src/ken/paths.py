"""Filesystem locations: project root discovery (like git finds .git) and global dirs."""

from __future__ import annotations

from pathlib import Path

from platformdirs import user_config_dir

KEN_DIR_NAME = ".ken"
CONFIG_FILE_NAME = "config.toml"
APP_NAME = "ken"


def find_project_root(start: Path) -> Path | None:
    """Return the nearest ancestor of `start` (inclusive) that contains a `.ken/` dir."""
    current = start.resolve()
    for candidate in (current, *current.parents):
        if (candidate / KEN_DIR_NAME).is_dir():
            return candidate
    return None


def ken_dir(root: Path) -> Path:
    return root / KEN_DIR_NAME


def project_config_path(root: Path) -> Path:
    return ken_dir(root) / CONFIG_FILE_NAME


def global_config_dir() -> Path:
    return Path(user_config_dir(APP_NAME, appauthor=False))


def global_config_path() -> Path:
    return global_config_dir() / CONFIG_FILE_NAME
