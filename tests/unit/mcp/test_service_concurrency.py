"""M4: a slow auto-refresh (embedding changed files) must not block other tool calls."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from fakes import FakeEmbedder
from ken.config import Settings
from ken.mcp.service import KenService
from ken.models.profiles import get_profile
from mcp_helpers import settings_loader

WAIT_S = 10.0


class BlockingEmbedder(FakeEmbedder):
    """embed_documents (used only by the refresh) waits until the test releases it."""

    started: threading.Event
    release: threading.Event

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.started.set()
        assert self.release.wait(WAIT_S), "test never released the embedder"
        return super().embed_documents(texts)


def _service(root: Path, started: threading.Event, release: threading.Event) -> KenService:
    def factory(settings: Settings) -> FakeEmbedder:
        embedder = BlockingEmbedder(profile=get_profile(settings.embed.model), dimension=16)
        embedder.started, embedder.release = started, release
        return embedder

    return KenService(root, embedder_factory=factory, settings_loader=settings_loader(), check_interval_s=0.0)


def _in_thread(fn: Callable[[], Any]) -> tuple[threading.Thread, dict[str, Any]]:
    box: dict[str, Any] = {}

    def run() -> None:
        try:
            box["out"] = fn()
        except BaseException as exc:  # surfaced by the assertions below
            box["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, box


def _finish(thread: threading.Thread, box: dict[str, Any]) -> Any:
    thread.join(WAIT_S)
    assert not thread.is_alive(), "tool call blocked"
    assert "error" not in box, box.get("error")
    return box["out"]


def test_search_completes_while_refresh_is_running(repo: Path) -> None:
    started, release = threading.Event(), threading.Event()
    service = _service(repo, started, release)
    try:
        assert service.search("retry").data["results"]  # opens index + embedder, nothing stale yet
        changed = repo / "net.py"
        changed.write_text("def circuit_breaker_open():\n    return True\n", encoding="utf-8")
        later = time.time() + 5
        os.utime(changed, (later, later))

        refresher, refresh_box = _in_thread(lambda: service.search("circuit_breaker_open"))
        assert started.wait(WAIT_S), "refresh never reached the embedder"

        out = _finish(*_in_thread(lambda: service.search("retries backoff")))
        assert out.data["results"]
        assert out.data["index_updating"] is True
        assert "index is updating" in out.text
        symbols = _finish(*_in_thread(lambda: service.find_symbol("TokenStore")))
        assert symbols.data["results"] and symbols.data["index_updating"] is True
        assert _finish(*_in_thread(service.status)).data["chunks"] > 0
        assert refresher.is_alive()  # the refresh really was in progress the whole time

        release.set()
        refreshed = _finish(refresher, refresh_box)
        assert refreshed.data["refreshed_files"] == 1
        assert refreshed.data["results"][0]["rel_path"] == "net.py"
        after = service.search("circuit_breaker_open")
        assert after.data["index_updating"] is False and after.data["stale_files"] == 0
    finally:
        release.set()
        service.close()


class SlowQueryEmbedder(FakeEmbedder):
    """embed_query (cold model reload) waits until the test releases it."""

    started: threading.Event
    release: threading.Event

    def embed_query(self, text: str) -> list[float]:
        if text == "slow one":
            self.started.set()
            assert self.release.wait(WAIT_S), "test never released the embedder"
        return super().embed_query(text)


def test_slow_query_embedding_does_not_block_other_tools(repo: Path) -> None:
    started, release = threading.Event(), threading.Event()

    def factory(settings: Settings) -> FakeEmbedder:
        embedder = SlowQueryEmbedder(profile=get_profile(settings.embed.model), dimension=16)
        embedder.started, embedder.release = started, release
        return embedder

    service = KenService(repo, embedder_factory=factory, settings_loader=settings_loader(), check_interval_s=60.0)
    try:
        assert service.search("retry").data["results"]
        slow, slow_box = _in_thread(lambda: service.search("slow one"))
        assert started.wait(WAIT_S), "search never reached embed_query"
        assert _finish(*_in_thread(lambda: service.find_symbol("TokenStore"))).data["results"]
        assert _finish(*_in_thread(service.status)).data["chunks"] > 0
        assert slow.is_alive()  # the slow embedding really was in progress
        release.set()
        assert _finish(slow, slow_box).data is not None
    finally:
        release.set()
        service.close()
