from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from ken.config import load_settings
from ken.errors import ConfigError


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_defaults_load() -> None:
    s = load_settings(env={})
    assert s.ollama.host == "http://localhost:11434"
    assert s.llm.num_ctx >= 8192
    assert s.chunk.strategy == "treesitter"
    assert [t.min_score for t in s.tiers] == sorted((t.min_score for t in s.tiers), reverse=True)
    assert s.tiers[-1].min_score == 0.0


def test_precedence_defaults_global_project_env(isolated_global_config: Path, project: Path) -> None:
    _write(isolated_global_config, '[search]\nk = 7\n[ollama]\nhost = "http://global:1"\n')
    _write(project / ".ken" / "config.toml", "[search]\nk = 9\n")
    s = load_settings(project, env={"OLLAMA_HOST": "envhost:11434"})
    assert s.search.k == 9  # project beats global
    assert s.search.rrf_k == 60  # untouched default survives merge
    assert s.ollama.host == "http://envhost:11434"  # env beats everything, scheme added


def test_global_applies_without_project(isolated_global_config: Path) -> None:
    _write(isolated_global_config, "[search]\nk = 7\n")
    assert load_settings(None, env={}).search.k == 7


def test_env_host_keeps_scheme_and_strips_slash() -> None:
    s = load_settings(env={"OLLAMA_HOST": "https://box:443/"})
    assert s.ollama.host == "https://box:443"


def test_arrays_replace_not_append(project: Path) -> None:
    _write(project / ".ken" / "config.toml", '[ingest]\nextra_deny = ["*.secret"]\n')
    assert load_settings(project, env={}).ingest.extra_deny == ("*.secret",)


def test_user_embedder_profile(project: Path) -> None:
    _write(
        project / ".ken" / "config.toml",
        '[embedders."my-embed"]\nquery_template = "q: {text}"\nmax_input_tokens = 512\n',
    )
    profile = load_settings(project, env={}).embedder_profiles["my-embed"]
    assert profile.query_template == "q: {text}"
    assert profile.doc_template == "{text}"
    assert profile.max_input_tokens == 512


@pytest.mark.parametrize(
    ("toml", "match"),
    [
        ("bogus = 1\n", "Unknown config keys"),
        ("[search]\nkk = 1\n", r"Unknown keys in \[search\]"),
        ('[chunk]\nstrategy = "magic"\n', "must be one of"),
        ('[embedders."x"]\nwat = 1\n', r"Invalid \[embedders\]"),
        ("[[tiers]]\nname = 'x'\n", r"Invalid \[\[tiers\]\]"),
        ("not = [valid", "Invalid TOML"),
    ],
)
def test_bad_config_raises(project: Path, toml: str, match: str) -> None:
    _write(project / ".ken" / "config.toml", toml)
    with pytest.raises(ConfigError, match=match):
        load_settings(project, env={})


def test_settings_are_immutable() -> None:
    s = load_settings(env={})
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.search.k = 3  # type: ignore[misc]
    with pytest.raises(TypeError):
        s.embedder_profiles["x"] = None  # type: ignore[index]
