from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from ken.errors import KenError, NoIndex
from ken.mcp.freshness import detect_stale
from ken.mcp.guard import ServeGuard
from ken.store.db import Index, write_lock
from ken.store.indexer import add_folder
from mcp_helpers import fake_embedder, settings_loader, write_repo


def _bump(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    later = time.time() + 5
    os.utime(path, (later, later))


def test_search_returns_cited_results(repo: Path, make_service) -> None:
    out = make_service(repo).search("retry failed HTTP requests", k=3)
    paths = [r["rel_path"] for r in out.data["results"]]
    assert "net.py" in paths
    first = out.data["results"][0]
    assert {"location", "line_start", "line_end", "snippet", "symbol", "score"} <= set(first)
    assert "explain" not in first
    assert out.data["degraded"] is False and out.data["stale_files"] == 0
    assert "net.py:1-3" in out.text


def test_search_k_is_clamped_and_filters_apply(repo: Path, make_service) -> None:
    service = make_service(repo)
    assert len(service.search("token", k=500).data["results"]) <= 20
    only_md = service.search("retries backoff", lang="markdown").data["results"]
    assert only_md and all(r["rel_path"].endswith(".md") for r in only_md)
    with pytest.raises(KenError, match="symbol_type"):
        service.search("x", symbol_type="banana")
    with pytest.raises(KenError, match="Empty"):
        service.search("   ")


def test_find_symbol_works_with_ollama_down(repo: Path, make_service) -> None:
    service = make_service(repo, down=True)
    found = service.find_symbol("TokenStore.getUserToken")
    assert found.data["results"][0]["location"] == "auth/tokens.py:2-4"
    assert "getUserToken" in found.text


def test_search_degrades_to_keyword_when_ollama_down(repo: Path, make_service) -> None:
    out = make_service(repo, down=True).search("getUserToken")
    assert out.data["degraded"] is True
    assert out.data["results"][0]["rel_path"] == "auth/tokens.py"
    assert "keyword only" in out.text and "not running" in out.text


def test_no_index_is_a_clear_error_then_recovers(tmp_path: Path, make_service) -> None:
    root = write_repo(tmp_path / "late")
    service = make_service(root)
    with pytest.raises(NoIndex, match="ken add"):
        service.search("retry")
    settings = settings_loader()(root)
    add_folder(root, settings, fake_embedder(settings))
    assert service.search("retry").data["results"]


def test_auto_refresh_reindexes_small_change(repo: Path, make_service) -> None:
    service = make_service(repo)
    _bump(repo / "net.py", "def circuit_breaker_open():\n    '''Trip after repeated failures.'''\n    return True\n")
    out = service.search("circuit_breaker_open")
    assert out.data["refreshed_files"] == 1 and out.data["stale_files"] == 0
    assert out.data["results"][0]["rel_path"] == "net.py"
    assert "Re-indexed 1" in out.text


def test_too_many_stale_files_flags_instead_of_reindexing(repo: Path, make_service) -> None:
    service = make_service(repo, auto_refresh_max_files=1)
    for i in range(3):
        (repo / f"new_{i}.py").write_text(f"def fresh_{i}():\n    return {i}\n", encoding="utf-8")
    out = service.search("fresh_0")
    assert out.data["stale_files"] == 3 and out.data["refreshed_files"] == 0
    assert "ken add" in out.text
    assert "new_0.py" not in Index.open(repo, settings_loader()(repo)).files()


def test_auto_refresh_off_only_reports(repo: Path, make_service) -> None:
    service = make_service(repo, auto_refresh=False)
    _bump(repo / "net.py", "def other():\n    return 2\n")
    out = service.search("other")
    assert out.data["stale_files"] == 1 and out.data["refreshed_files"] == 0


def test_locked_index_serves_current_data(repo: Path, make_service) -> None:
    service = make_service(repo)
    _bump(repo / "net.py", "def locked_case():\n    return 3\n")
    with write_lock(repo):
        out = service.search("retry")
    assert out.data["index_updating"] is True and out.data["results"]
    assert "another ken process" in out.text


def test_touched_unchanged_file_is_not_stale_after_refresh(repo: Path, make_service) -> None:
    service = make_service(repo)
    _bump(repo / "net.py", (repo / "net.py").read_text(encoding="utf-8"))
    service.search("retry")
    index = Index.open(repo, settings_loader()(repo))
    assert detect_stale(index, settings_loader()(repo)).count == 0


def test_status_reports_index(repo: Path, make_service) -> None:
    out = make_service(repo).status()
    assert out.data["files"] == 3 and out.data["chunks"] > 0
    assert out.data["embedder_matches"] is True and out.data["stale_files"] == 0
    assert str(repo) in out.text and "stale files: 0" in out.text


def test_results_from_now_ignored_files_are_withheld(repo: Path, make_service) -> None:
    service = make_service(repo, auto_refresh=False)
    (repo / ".kenignore").write_text("net.py\n", encoding="utf-8")
    out = service.search("retry_request")
    assert all(r["rel_path"] != "net.py" for r in out.data["results"])
    assert "withheld" in out.text


def test_guard_rejects_traversal_and_secrets(repo: Path) -> None:
    guard = ServeGuard.for_root(repo, settings_loader()(repo))
    assert guard.path_allowed("net.py")
    assert not guard.path_allowed("../outside.py")
    assert not guard.path_allowed(".env")
    assert not guard.path_allowed(".git/config")


def test_oversized_filters_rejected(repo: Path, make_service) -> None:
    service = make_service(repo)
    with pytest.raises(KenError, match="too long"):
        service.search("retry", path_glob="a" * 500)
    with pytest.raises(KenError, match="wildcards"):
        service.search("retry", path_glob="*?" * 10)


def test_embedder_switch_while_running_reloads_settings(repo: Path) -> None:
    import dataclasses

    from ken.mcp.service import KenService
    from ken.store.reindex import reindex_folder

    model = {"name": None}

    def loader(root):
        settings = settings_loader()(root)
        if model["name"] is None:
            return settings
        return dataclasses.replace(settings, embed=dataclasses.replace(settings.embed, model=model["name"]))

    service = KenService(repo, embedder_factory=fake_embedder, settings_loader=loader, check_interval_s=60.0)
    try:
        assert not service.search("retry").data["degraded"]
        model["name"] = "qwen3-embedding:0.6b"  # `ken model embedder ...` + `ken reindex` in another shell
        switched = loader(repo)
        reindex_folder(repo, switched, fake_embedder(switched))
        after = service.search("retry")
        assert not after.data["degraded"], after.text
        assert "ken reindex" not in after.text
    finally:
        service.close()
