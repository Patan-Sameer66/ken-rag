"""Filesystem locations: project root discovery (like git finds .git) and global dirs."""

from __future__ import annotations

from pathlib import Path

from platformdirs import user_cache_dir, user_config_dir

KEN_DIR_NAME = ".ken"
INDEX_MARKER = "meta.json"
CONFIG_FILE_NAME = "config.toml"
APP_NAME = "ken"


def find_project_root(start: Path) -> Path | None:
    """Return the nearest ancestor of `start` (inclusive) holding a ken index (`.ken/meta.json`).

    A bare `.ken/` dir is not enough: other tools (or old prototypes) may own one, e.g. in $HOME.
    """
    current = start.resolve()
    for candidate in (current, *current.parents):
        try:
            if (candidate / KEN_DIR_NAME / INDEX_MARKER).is_file():
                return candidate
        except OSError:  # unreadable ancestor (permissions, network drive): keep walking
            continue
    return None


def ken_dir(root: Path) -> Path:
    return root / KEN_DIR_NAME


def project_config_path(root: Path) -> Path:
    return ken_dir(root) / CONFIG_FILE_NAME


def global_config_dir() -> Path:
    return Path(user_config_dir(APP_NAME, appauthor=False))


def global_config_path() -> Path:
    return global_config_dir() / CONFIG_FILE_NAME


def global_cache_dir() -> Path:
    """Machine-wide cache (explicitly downloaded ONNX models, eval clones)."""
    return Path(user_cache_dir(APP_NAME, appauthor=False))


def project_cache_dir(root: Path) -> Path:
    return ken_dir(root) / "cache"
