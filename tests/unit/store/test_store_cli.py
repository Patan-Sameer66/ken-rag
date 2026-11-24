"""`ken add/status/list/clear` end to end with a fake embedder (no Ollama)."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from fakes import FakeEmbedder
from ken.cli.app import app
from ken.models.profiles import get_profile

runner = CliRunner()


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "app.py").write_text("def handle_login(user):\n    return user\n", encoding="utf-8")
    (tmp_path / "notes.md").write_text("# Notes\n\nLogin flow details.\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "ken.cli.commands.add.create_embedder",
        lambda settings: FakeEmbedder(profile=get_profile(settings.embed.model), dimension=8),
    )
    return tmp_path


def invoke(*args: str):
    result = runner.invoke(app, list(args), catch_exceptions=False)
    return result


def test_add_then_status_clean(repo: Path) -> None:
    added = invoke("add", ".")
    assert added.exit_code == 0, added.output
    assert "2 new" in added.output and (repo / ".ken" / "meta.json").is_file()
    status = invoke("status")
    assert status.exit_code == 0 and "up to date" in status.output


def test_status_shows_changes(repo: Path) -> None:
    invoke("add", ".")
    (repo / "app.py").write_text("def handle_logout():\n    pass\n", encoding="utf-8")
    (repo / "new.py").write_text("def fresh():\n    pass\n", encoding="utf-8")
    (repo / "notes.md").unlink()
    output = invoke("status").output
    assert "modified:" in output and "app.py" in output
    assert "new:" in output and "new.py" in output
    assert "deleted:" in output and "notes.md" in output


def test_list_shows_files(repo: Path) -> None:
    invoke("add", ".")
    output = invoke("list").output
    assert "app.py" in output and "notes.md" in output and "2 files" in output


def test_add_subfolder_updates_parent_index(repo: Path) -> None:
    invoke("add", ".")
    (repo / "sub").mkdir()
    (repo / "sub" / "x.py").write_text("def x():\n    pass\n", encoding="utf-8")
    result = invoke("add", "sub")
    output = " ".join(result.output.split())  # long tmp paths make rich wrap lines
    assert "inside the index" in output and "1 new" in output
    assert not (repo / "sub" / ".ken").exists()


def test_clear_requires_confirmation(repo: Path) -> None:
    invoke("add", ".")
    declined = runner.invoke(app, ["clear"], input="n\n")
    assert declined.exit_code == 1 and (repo / ".ken").exists()
    assert invoke("clear", "--yes").exit_code == 0
    assert not (repo / ".ken").exists()


def test_commands_without_index_explain_fix(repo: Path) -> None:
    for command in ("status", "list", "clear"):
        result = runner.invoke(app, [command])
        assert result.exit_code != 0
        assert "NoIndex" in type(result.exception).__name__ or "No ken index" in str(result.exception)


def test_add_rejects_files(repo: Path) -> None:
    result = runner.invoke(app, ["add", "app.py"])
    assert result.exit_code != 0 and "not a directory" in str(result.exception)


def test_clear_removes_marker_first_even_if_rmtree_fails(repo: Path, monkeypatch) -> None:
    import shutil

    invoke("add", ".")

    def failing_rmtree(path, *a, **k):
        raise PermissionError("file in use")

    monkeypatch.setattr(shutil, "rmtree", failing_rmtree)
    result = runner.invoke(app, ["clear", "--yes"])
    assert result.exit_code != 0 and "already disabled" in result.exception.fix
    assert not (repo / ".ken" / "meta.json").exists()
