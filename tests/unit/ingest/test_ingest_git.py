from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from ken.ingest import git

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git binary not installed")


def _init_repo(path: Path) -> None:
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    (path / "a.txt").write_text("hi\n", encoding="utf-8")
    env = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
    subprocess.run(["git", "-C", str(path), "add", "a.txt"], check=True)
    subprocess.run(["git", "-C", str(path), *env, "commit", "-q", "-m", "init"], check=True)


@needs_git
def test_repo_info_in_git_repo(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    sub = tmp_path / "sub"
    sub.mkdir()
    info = git.repo_info(sub)
    assert info.is_repo
    assert info.toplevel is not None and info.toplevel.resolve() == tmp_path.resolve()
    assert info.head is not None and len(info.head) == 40


@needs_git
def test_repo_info_plain_folder(tmp_path: Path) -> None:
    info = git.repo_info(tmp_path)
    assert info == git.GitInfo(is_repo=False, toplevel=None, head=None)


def test_repo_info_without_git_binary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    empty = tmp_path / "empty-bin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    assert git.git_executable() is None
    assert git.repo_info(tmp_path) == git.GitInfo(is_repo=False, toplevel=None, head=None)


def test_repo_info_timeout_falls_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise subprocess.TimeoutExpired(cmd="git", timeout=1)

    monkeypatch.setattr(git, "git_executable", lambda: "git")
    monkeypatch.setattr(git.subprocess, "run", boom)
    assert git.repo_info(tmp_path).is_repo is False


def test_repo_info_oserror_falls_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise OSError("exec format error")

    monkeypatch.setattr(git, "git_executable", lambda: "git")
    monkeypatch.setattr(git.subprocess, "run", boom)
    assert git.repo_info(tmp_path).is_repo is False


@needs_git
def test_repo_without_commits_has_no_head(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    info = git.repo_info(tmp_path)
    assert info.is_repo and info.head is None


@needs_git
def test_non_ascii_repo_path(tmp_path: Path) -> None:
    repo = tmp_path / "café-проект"
    repo.mkdir()
    _init_repo(repo)
    info = git.repo_info(repo)
    assert info.toplevel is not None and info.toplevel.resolve() == repo.resolve()
