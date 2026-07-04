"""Unit tests for ken_rag.config.paths."""
from __future__ import annotations

from pathlib import Path

from ken_rag.config.paths import config_path, data_dir, db_path, root_from_db_path


def test_data_dir():
    root = Path("/some/project")
    assert data_dir(root) == root / ".ken"


def test_db_path():
    root = Path("/some/project")
    assert db_path(root) == root / ".ken" / "lancedb"


def test_config_path():
    root = Path("/some/project")
    assert config_path(root) == root / ".ken" / "config.json"


def test_root_from_db_path_inverts_db_path():
    root = Path("/some/project")
    assert root_from_db_path(db_path(root)) == root


def test_root_from_db_path_windows_style():
    root = Path("E:/projects/my-app")
    assert root_from_db_path(db_path(root)) == root
