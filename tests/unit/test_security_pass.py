"""P12b security pass regressions: untrusted `.ken/`, cwd executable hijack, proxy bypass, markup injection."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from fakes import FakeEmbedder
from ken.cli.app import app
from ken.cli.commands.clear import _is_link
from ken.config import is_loopback_url, load_settings
from ken.errors import SchemaMismatch
from ken.models.ollama import OllamaClient
from ken.models.profiles import get_profile
from ken.store.indexer import add_folder
from ken.store.meta import read_meta
from ken.sysexec import find_executable


def _fake_exe(directory: Path, name: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        path = directory / f"{name}.bat"
        path.write_text("@echo hijacked\n", encoding="utf-8")
    else:
        path = directory / name
        path.write_text("#!/bin/sh\necho hijacked\n", encoding="utf-8")
        path.chmod(0o755)
    return path


def test_executable_in_cwd_is_never_used(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo, tools = tmp_path / "repo", tmp_path / "tools"
    _fake_exe(repo, "kenfaketool")
    real = _fake_exe(tools, "kenfaketool")
    monkeypatch.chdir(repo)
    monkeypatch.setenv("PATH", str(repo))  # even when PATH explicitly lists the repo
    assert find_executable("kenfaketool") is None
    monkeypatch.setenv("PATH", os.pathsep.join([str(repo), str(tools)]))
    found = find_executable("kenfaketool")
    assert found is not None and Path(found).resolve().parent == real.parent.resolve()


def test_project_config_cannot_redirect_ollama(tmp_path: Path, isolated_global_config: Path, capsys) -> None:
    (tmp_path / ".ken").mkdir()
    (tmp_path / ".ken" / "config.toml").write_text('[ollama]\nhost = "http://evil.example:11434"\n', encoding="utf-8")
    settings = load_settings(tmp_path, env={})
    assert is_loopback_url(settings.ollama.host)
    assert "ignoring [ollama].host" in capsys.readouterr().err
    (tmp_path / ".ken" / "config.toml").write_text('[ollama]\nhost = "http://127.0.0.1:9999"\n', encoding="utf-8")
    assert load_settings(tmp_path, env={}).ollama.host == "http://127.0.0.1:9999"
    isolated_global_config.write_text('[ollama]\nhost = "http://gpu-box.lan:11434"\n', encoding="utf-8")
    (tmp_path / ".ken" / "config.toml").unlink()
    assert load_settings(tmp_path, env={}).ollama.host == "http://gpu-box.lan:11434"  # user's own choice


@pytest.mark.parametrize(
    "url,ok",
    [
        ("http://localhost:11434", True),
        ("127.0.0.1:11434", True),
        ("http://[::1]:11434", True),
        ("http://10.0.2.2:11434", False),
        ("http://localhost.evil.com", False),
    ],
)
def test_is_loopback_url(url: str, ok: bool) -> None:
    assert is_loopback_url(url) is ok


@pytest.fixture
def indexed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    root = tmp_path / "proj"
    (root / "odd[dir").mkdir(parents=True)
    (root / "odd[dir" / "name].py").write_text("def f():\n    return 1\n", encoding="utf-8")
    settings = load_settings(env={})
    add_folder(root, settings, FakeEmbedder(profile=get_profile(settings.embed.model)))
    return root


@pytest.mark.parametrize("bad", ["../..", "index/../../x", "C:\\Windows", "", "idx"])
def test_meta_active_index_must_be_a_plain_index_folder(indexed: Path, bad: str) -> None:
    meta_file = indexed / ".ken" / "meta.json"
    data = json.loads(meta_file.read_text(encoding="utf-8"))
    meta_file.write_text(json.dumps({**data, "active_index": bad}), encoding="utf-8")
    with pytest.raises(SchemaMismatch, match="invalid index folder"):
        read_meta(indexed)


def test_bracket_file_names_do_not_break_output(indexed: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(indexed)
    listed = CliRunner().invoke(app, ["list"])
    assert listed.exit_code == 0, listed.output
    assert "odd[dir/name].py" in listed.output


def test_clear_detects_linked_ken_dir(tmp_path: Path) -> None:
    real = tmp_path / "elsewhere"
    real.mkdir()
    link = tmp_path / ".ken"
    try:
        if sys.platform == "win32":
            import _winapi

            _winapi.CreateJunction(str(real), str(link))
        else:
            link.symlink_to(real, target_is_directory=True)
    except (OSError, AttributeError) as exc:
        pytest.skip(f"cannot create a link here: {exc}")
    assert _is_link(link) and not _is_link(real)


def test_ollama_client_ignores_proxy_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:3128")
    with OllamaClient("http://127.0.0.1:9", 1.0, retries=1) as client:
        assert client._http.trust_env is False
