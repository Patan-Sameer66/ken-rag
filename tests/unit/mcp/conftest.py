"""MCP test fixtures: a small indexed repo and a KenService wired to fakes (no Ollama, no network)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from fakes import FakeEmbedder
from ken.config import Settings
from ken.mcp.service import KenService
from ken.models.profiles import get_profile
from ken.store.indexer import add_folder
from mcp_helpers import DownEmbedder, fake_embedder, settings_loader, write_repo


@pytest.fixture(autouse=True)
def git_ceiling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = write_repo(tmp_path / "proj")
    settings = settings_loader()(root)
    add_folder(root, settings, fake_embedder(settings))
    return root


@pytest.fixture
def make_service() -> Callable[..., KenService]:
    created: list[KenService] = []

    def make(start: Path, *, down: bool = False, auto_refresh: bool | None = None, **mcp_changes: object) -> KenService:
        def factory(settings: Settings) -> FakeEmbedder:
            if down:
                return DownEmbedder(profile=get_profile(settings.embed.model), dimension=16)
            return fake_embedder(settings)

        service = KenService(
            start,
            auto_refresh=auto_refresh,
            embedder_factory=factory,
            settings_loader=settings_loader(**mcp_changes),
            check_interval_s=0.0,
        )
        created.append(service)
        return service

    yield make
    for service in created:
        service.close()
