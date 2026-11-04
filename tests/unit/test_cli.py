from __future__ import annotations

import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ken import __version__
from ken.cli.app import app, main

runner = CliRunner()

COMMANDS = ["setup", "add", "search", "ask", "chat", "mcp", "status", "list", "model", "reindex", "clear"]


def test_help_lists_all_commands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for name in COMMANDS:
        assert name in result.output


def test_eval_is_hidden_but_callable() -> None:
    assert " eval " not in runner.invoke(app, ["--help"]).output
    assert runner.invoke(app, ["eval", "--help"]).exit_code == 0


def test_model_subcommands() -> None:
    output = runner.invoke(app, ["model", "--help"]).output
    for name in ["list", "use", "embedder", "pull"]:
        assert name in output


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_stub_command_exits_nonzero() -> None:
    result = runner.invoke(app, ["search", "foo"])
    assert result.exit_code == 1


def test_main_prints_config_error_and_exits_1(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (project / ".ken" / "config.toml").write_text("bogus = 1\n", encoding="utf-8")
    monkeypatch.chdir(project)
    monkeypatch.setattr(sys, "argv", ["ken", "status"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    assert "Unknown config keys" in capsys.readouterr().out
