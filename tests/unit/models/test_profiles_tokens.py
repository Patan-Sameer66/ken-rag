from __future__ import annotations

import pytest

from ken.errors import ConfigError
from ken.models.profiles import builtin_profiles, get_profile, profile_hash, render
from ken.models.tokens import chunk_token_cap, estimate_tokens, max_chars_for
from ken.models.types import EmbedderProfile


def test_builtin_profiles_all_have_text_placeholder() -> None:
    profiles = builtin_profiles()
    assert {"nomic-embed-text", "qwen3-embedding", "embeddinggemma", "all-minilm"} <= set(profiles)
    for p in profiles.values():
        assert "{text}" in p.query_template and "{text}" in p.doc_template


@pytest.mark.parametrize(
    ("model", "query_prefix"),
    [
        ("nomic-embed-text", "search_query: "),
        ("nomic-embed-text:latest", "search_query: "),
        ("qwen3-embedding:0.6b", "Instruct: "),
        ("qwen3-embedding:4b", "Instruct: "),
    ],
)
def test_lookup_by_exact_latest_and_family(model: str, query_prefix: str) -> None:
    profile = get_profile(model)
    assert profile.name == model  # resolved profile carries the real model name
    assert render(profile.query_template, "x").startswith(query_prefix)


def test_unknown_model_gets_generic_profile() -> None:
    p = get_profile("brand-new-embedder:1b")
    assert p == EmbedderProfile(name="brand-new-embedder:1b")
    assert render(p.query_template, "hi") == "hi"


def test_user_override_beats_builtin() -> None:
    override = {"nomic-embed-text": EmbedderProfile("nomic-embed-text", "Q {text}", "D {text}", 100)}
    p = get_profile("nomic-embed-text:latest", override)
    assert (p.query_template, p.max_input_tokens) == ("Q {text}", 100)


def test_invalid_override_rejected() -> None:
    with pytest.raises(ConfigError, match="must contain"):
        get_profile("m", {"m": EmbedderProfile("m", query_template="no placeholder")})
    with pytest.raises(ConfigError, match="max_input_tokens"):
        get_profile("m", {"m": EmbedderProfile("m", max_input_tokens=0)})


def test_render_is_brace_safe() -> None:
    assert render("search_document: {text}", "def f(): return {'a': {}}") == (
        "search_document: def f(): return {'a': {}}"
    )


def test_profile_hash_tracks_vector_space() -> None:
    a = get_profile("nomic-embed-text")
    assert profile_hash(a) == profile_hash(get_profile("nomic-embed-text"))
    assert profile_hash(a) != profile_hash(get_profile("qwen3-embedding:0.6b"))
    changed = EmbedderProfile(a.name, a.query_template, "other: {text}", a.max_input_tokens)
    assert profile_hash(changed) != profile_hash(a)
    bigger_window = EmbedderProfile(a.name, a.query_template, a.doc_template, 9999)
    assert profile_hash(bigger_window) == profile_hash(a)  # window size does not change vectors
    assert profile_hash(get_profile("nomic-embed-text:latest")) == profile_hash(a)  # same model
    assert profile_hash(a, backend="onnx") != profile_hash(a)


def test_token_estimates() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("x" * 400, "prose") == 115  # 400/4*1.15
    assert estimate_tokens("x" * 350, "code") == 115  # 350/3.5*1.15
    assert estimate_tokens("x" * 350, "code") > estimate_tokens("x" * 350, "prose")
    assert estimate_tokens("x" * max_chars_for(800, "code"), "code") <= 800


def test_chunk_token_cap() -> None:
    assert chunk_token_cap(800, 2048) == 800
    assert chunk_token_cap(800, 256) == 204
    assert chunk_token_cap(800, 1) == 1
