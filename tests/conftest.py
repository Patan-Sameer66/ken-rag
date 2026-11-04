"""Shared fixtures. Every test is isolated from the developer's real global ken config."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))


def _ollama_reachable() -> bool:
    import httpx

    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    if not host.startswith(("http://", "https://")):
        host = f"http://{host}"
    try:
        return httpx.get(f"{host}/api/version", timeout=1.0).status_code == 200
    except httpx.HTTPError:
        return False


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if not any(item.get_closest_marker("ollama") for item in items) or _ollama_reachable():
        return
    skip = pytest.mark.skip(reason="Ollama not reachable (start with `ollama serve`)")
    for item in items:
        if item.get_closest_marker("ollama"):
            item.add_marker(skip)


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
