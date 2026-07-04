"""Unit tests for GlobalRegistry."""
from __future__ import annotations

from pathlib import Path

from ken_rag.registry.global_registry import GlobalRegistry


def test_register_then_list_roots_roundtrip(tmp_path):
    reg_path = tmp_path / "registry.json"
    registry = GlobalRegistry(reg_path)
    project = tmp_path / "project-a"
    project.mkdir()

    registry.register(project)

    roots = registry.list_roots()
    assert roots == [project.resolve()]


def test_register_same_root_twice_no_duplicates(tmp_path):
    reg_path = tmp_path / "registry.json"
    registry = GlobalRegistry(reg_path)
    project = tmp_path / "project-a"
    project.mkdir()

    registry.register(project)
    registry.register(project)

    roots = registry.list_roots()
    assert roots == [project.resolve()]


def test_register_multiple_roots(tmp_path):
    reg_path = tmp_path / "registry.json"
    registry = GlobalRegistry(reg_path)
    project_a = tmp_path / "project-a"
    project_b = tmp_path / "project-b"
    project_a.mkdir()
    project_b.mkdir()

    registry.register(project_a)
    registry.register(project_b)

    roots = registry.list_roots()
    assert set(roots) == {project_a.resolve(), project_b.resolve()}


def test_list_roots_missing_file_returns_empty(tmp_path):
    reg_path = tmp_path / "does_not_exist" / "registry.json"
    registry = GlobalRegistry(reg_path)

    assert registry.list_roots() == []


def test_register_creates_file_when_missing(tmp_path):
    reg_path = tmp_path / "nested" / "dir" / "registry.json"
    registry = GlobalRegistry(reg_path)
    project = tmp_path / "project-a"
    project.mkdir()

    registry.register(project)

    assert reg_path.exists()
    assert registry.list_roots() == [project.resolve()]


def test_list_roots_malformed_json_returns_empty(tmp_path):
    reg_path = tmp_path / "registry.json"
    reg_path.write_text("{not valid json", encoding="utf-8")
    registry = GlobalRegistry(reg_path)

    assert registry.list_roots() == []


def test_default_path_respects_env_var(tmp_path, monkeypatch):
    custom = tmp_path / "custom-registry.json"
    monkeypatch.setenv("KEN_GLOBAL_REGISTRY", str(custom))

    assert GlobalRegistry.default_path() == custom


def test_default_path_falls_back_to_home(monkeypatch):
    monkeypatch.delenv("KEN_GLOBAL_REGISTRY", raising=False)

    assert GlobalRegistry.default_path() == Path.home() / ".ken" / "registry.json"


def test_open_default_uses_default_path(monkeypatch, tmp_path):
    custom = tmp_path / "custom-registry.json"
    monkeypatch.setenv("KEN_GLOBAL_REGISTRY", str(custom))

    registry = GlobalRegistry.open_default()
    project = tmp_path / "project-a"
    project.mkdir()
    registry.register(project)

    assert custom.exists()
