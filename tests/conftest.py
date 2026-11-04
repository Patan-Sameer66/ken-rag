"""Shared fixtures. Every test is isolated from the developer's real global ken config."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))


@pytest.fixture(autouse=True)
def isolated_global_config(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> Path:
    config_path = tmp_path_factory.mktemp("global-config") / "config.toml"
    monkeypatch.setattr("ken.config.global_config_path", lambda: config_path)
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    return config_path


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A project root with a .ken/ index marker."""
    (tmp_path / ".ken").mkdir()
    (tmp_path / ".ken" / "meta.json").write_text("{}", encoding="utf-8")
    return tmp_path
