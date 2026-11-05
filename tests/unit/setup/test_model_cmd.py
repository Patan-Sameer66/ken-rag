from __future__ import annotations

import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from fakes import FakeEmbedder
from ken.cli.app import app
from ken.config import load_settings
from ken.models.profiles import get_profile
from ken.setup.clients import detect_clients
from ken.setup.config_write import dumps, update_config
from ken.setup.models import has_model
from ken.store.indexer import add_folder
from ken.store.meta import read_meta

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

DEFAULTS = Path(__file__).resolve().parents[3] / "src" / "ken" / "defaults.toml"


def test_dumps_roundtrips_defaults() -> None:
    data = tomllib.loads(DEFAULTS.read_text(encoding="utf-8"))
    assert tomllib.loads(dumps(data)) == data


def test_update_config_merges(tmp_path: Path) -> None:
    path = tmp_path / "c" / "config.toml"
    update_config(path, {"llm": {"model": "a"}, "embed": {"batch_size": 8}})
    merged = update_config(path, {"llm": {"num_ctx": 4096}, "odd key": 'x"y'})
    assert merged["llm"] == {"model": "a", "num_ctx": 4096}
    assert tomllib.loads(path.read_text(encoding="utf-8")) == merged


def test_has_model_latest_equivalence() -> None:
    assert has_model(["nomic-embed-text:latest"], "nomic-embed-text")
    assert not has_model(["qwen2.5:3b"], "qwen2.5:7b")


def test_detect_clients(tmp_path: Path) -> None:
    (tmp_path / ".cursor").mkdir()
    found = detect_clients(which=lambda n: None, home=tmp_path, system="Linux", env={})
    assert not found.claude_code and found.cursor == tmp_path / ".cursor" and found.claude_desktop is None
    appdata = tmp_path / "AppData"
    (appdata / "Claude").mkdir(parents=True)
    win = detect_clients(which=lambda n: "claude.cmd", home=tmp_path, system="Windows", env={"APPDATA": str(appdata)})
    assert win.claude_code and win.claude_desktop == appdata / "Claude"


@pytest.fixture
def indexed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    (tmp_path / "a.py").write_text("def a():\n    return 1\n", encoding="utf-8")
    settings = load_settings(env={})
    add_folder(tmp_path, settings, FakeEmbedder(profile=get_profile(settings.embed.model)))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_model_embedder_sets_reindex_flag(indexed: Path, isolated_global_config: Path) -> None:
    result = CliRunner().invoke(app, ["model", "embedder", "mxbai-embed-large"])
    assert result.exit_code == 0, result.output
    assert tomllib.loads(isolated_global_config.read_text(encoding="utf-8"))["embed"]["model"] == "mxbai-embed-large"
    assert read_meta(indexed).reindex_required is True
    status = CliRunner().invoke(app, ["model", "list"])
    assert "reindex required" in status.output


def test_model_embedder_same_model_no_flag(indexed: Path) -> None:
    current = load_settings(env={}).embed.model
    assert CliRunner().invoke(app, ["model", "embedder", current]).exit_code == 0
    assert read_meta(indexed).reindex_required is False


def test_model_use_writes_llm(indexed: Path, isolated_global_config: Path) -> None:
    assert CliRunner().invoke(app, ["model", "use", "qwen2.5:3b"]).exit_code == 0
    assert tomllib.loads(isolated_global_config.read_text(encoding="utf-8"))["llm"]["model"] == "qwen2.5:3b"
    assert CliRunner().invoke(app, ["model", "use", "--project", "llama3.2:1b"]).exit_code == 0
    assert "llama3.2:1b" in (indexed / ".ken" / "config.toml").read_text(encoding="utf-8")
    bad = CliRunner().invoke(app, ["model", "use", 'evil"\nname'])
    assert bad.exit_code != 0


def test_no_args_without_tty_shows_help(isolated_global_config: Path) -> None:
    result = CliRunner().invoke(app, [])
    assert result.exit_code == 0 and "Usage" in result.output and not isolated_global_config.exists()


def test_embedder_reindex_prompt_runs_reindex(indexed: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import ken.cli.commands.model as model_cmd
    import ken.cli.commands.reindex as reindex_cmd

    calls = []
    monkeypatch.setattr(model_cmd, "_interactive", lambda: True)
    monkeypatch.setattr(model_cmd.Confirm, "ask", staticmethod(lambda *a, **k: True))
    monkeypatch.setattr(reindex_cmd, "reindex", lambda ctx: calls.append(ctx))
    result = CliRunner().invoke(app, ["model", "embedder", "mxbai-embed-large"])
    assert result.exit_code == 0, result.output
    assert len(calls) == 1


def test_backend_only_switch_needs_reindex(indexed: Path) -> None:
    current = load_settings(env={}).embed.model
    assert CliRunner().invoke(app, ["model", "embedder", current, "--backend", "onnx"]).exit_code == 0
    assert read_meta(indexed).reindex_required is True


def test_project_override_is_reported(indexed: Path) -> None:
    (indexed / ".ken" / "config.toml").write_text('[llm]\nmodel = "pinned:1b"\n', encoding="utf-8")
    result = CliRunner().invoke(app, ["model", "use", "qwen2.5:3b"])
    assert result.exit_code == 0 and "pinned:1b" in result.output and "--project" in result.output


def test_emitter_handles_profiles_and_tiers(tmp_path: Path) -> None:
    data = {
        "embedders": {"my-model:v1": {"query_template": "q: {text}", "doc_template": "d: {text}"}},
        "tiers": [{"name": "x", "min_score": 0.0, "llm": "a"}, {"name": "y", "min_score": 2.5, "llm": "b"}],
        "ingest": {"extra_deny": ["*.log", 'we"ird']},
    }
    assert tomllib.loads(dumps(data)) == data
