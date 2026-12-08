from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import pytest
from typer.testing import CliRunner

from fakes import FakeEmbedder
from ken.chunk.types import encode_symbols
from ken.cli.app import app
from ken.config import load_settings
from ken.errors import OllamaNotRunning
from ken.models.profiles import get_profile
from ken.search import hybrid
from ken.search.hybrid import search
from ken.search.query import fts_terms, plan_query
from ken.search.symbols import find_symbol
from ken.search.types import SearchFilters
from ken.store.indexer import add_folder

SRC = Path(__file__).resolve().parents[3] / "src" / "ken"


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "auth").mkdir()
    (tmp_path / "auth" / "tokens.py").write_text(
        "class TokenStore:\n"
        "    def getUserToken(self, user):\n"
        "        '''Return the session token for a user.'''\n"
        "        return self.tokens[user]\n\n"
        "    def revoke(self, user):\n"
        "        self.tokens.pop(user, None)\n" + "".join(f"        x{i} = {i}\n" for i in range(30)),
        encoding="utf-8",
    )
    (tmp_path / "net.go").write_text(
        "package net\n\nfunc RetryRequest(n int) error {\n\treturn nil\n}\n", encoding="utf-8"
    )
    (tmp_path / "guide.md").write_text(
        "# Guide\n\n" + "\n\n".join(f"Paragraph {i} explains how retries and backoff work." for i in range(40)),
        encoding="utf-8",
    )
    return tmp_path


@pytest.fixture
def setup(repo: Path):
    settings = load_settings(env={})
    embedder = FakeEmbedder(profile=get_profile(settings.embed.model), dimension=16)
    index, _ = add_folder(repo, settings, embedder)
    return index, embedder, settings


def test_plan_query_identifiers_shift_weights() -> None:
    ident = plan_query("where is getUserToken defined")
    natural = plan_query("where are tokens refreshed")
    assert ident.identifiers == ("getUserToken",) and ident.fts_weight > ident.vector_weight
    assert natural.identifiers == () and natural.vector_weight > natural.fts_weight
    assert plan_query("parse_config()").identifiers == ("parse_config",)
    assert plan_query("Index.open").identifiers == ("Index.open",)


def test_fts_terms_are_sanitized() -> None:
    terms = fts_terms('"quoted" (paren) a:b getUserToken OR AND -x')
    assert '"' not in terms and "(" not in terms and ":" not in terms
    assert "getusertoken" in terms.split() and "user" in terms.split()


def test_identifier_found_at_rank_one(setup) -> None:
    index, embedder, _ = setup
    response = search(index, embedder, "getUserToken", k=3, explain=True)
    top = response.results[0]
    assert top.rel_path == "auth/tokens.py" and any(b.startswith("exact symbol") for b in top.explain.boosts)
    assert top.location.startswith("auth/tokens.py:")


def _boosted(symbols: tuple[tuple[str, int, int], ...], query: str) -> tuple[float, list[str]]:
    cand = hybrid._Candidate({"symbols": encode_symbols(symbols)})
    hybrid._apply_symbol_boost(cand, plan_query(query), unit=1.0)
    return cand.score, cand.boosts


def test_class_name_boosts_its_method_chunks_when_the_class_was_split() -> None:
    # big classes are chunked per method: no chunk carries the bare class name
    init, init_boosts = _boosted((("Transport.__init__", 10, 40),), "Transport")
    close, close_boosts = _boosted((("Transport.aclose", 42, 44),), "Transport")
    whole, _ = _boosted((("Transport", 1, 50), ("Transport.__init__", 10, 40)), "Transport")
    other, _ = _boosted((("Pool.aclose", 1, 3),), "Transport")
    assert whole > init > close > other == 0  # class chunk > constructor > other members > unrelated
    assert init_boosts == ["constructor of Transport"] and close_boosts == ["member of Transport"]


def test_snake_query_finds_camel_symbol(setup) -> None:
    index, embedder, _ = setup
    paths = [r.rel_path for r in search(index, embedder, "get_user_token", k=3).results]
    assert paths[0] == "auth/tokens.py"


def test_degraded_without_or_with_failing_embedder(setup, monkeypatch) -> None:
    index, embedder, _ = setup
    offline = search(index, None, "RetryRequest", k=2)
    assert offline.degraded and offline.results[0].symbol == "RetryRequest"

    def down(text):
        raise OllamaNotRunning("Cannot reach Ollama.")

    monkeypatch.setattr(embedder, "embed_query", down)
    failing = search(index, embedder, "RetryRequest", k=2)
    assert failing.degraded and any("keyword" in n for n in failing.notes)
    assert failing.results[0].symbol == "RetryRequest"


def test_filters(setup) -> None:
    index, embedder, _ = setup
    go_only = search(index, embedder, "retry", k=5, filters=SearchFilters(lang="go"))
    assert {r.language for r in go_only.results} == {"go"}
    docs = search(index, embedder, "retry", k=5, filters=SearchFilters(symbol_type="doc"))
    assert docs.results and {r.symbol_type for r in docs.results} == {"doc"}
    under = search(index, embedder, "token", k=5, filters=SearchFilters(path_glob="auth"))
    assert under.results and all(r.rel_path.startswith("auth/") for r in under.results)
    globbed = search(index, embedder, "token", k=5, filters=SearchFilters(path_glob="**/*.go"))
    assert all(r.rel_path.endswith(".go") for r in globbed.results)


def test_overlapping_chunks_deduped(setup) -> None:
    index, embedder, _ = setup
    results = search(index, embedder, "retries backoff paragraph", k=10).results
    doc = [r for r in results if r.rel_path == "guide.md"]
    for i, a in enumerate(doc):
        for b in doc[i + 1 :]:
            shared = min(a.line_end, b.line_end) - max(a.line_start, b.line_start) + 1
            assert shared <= 0.5 * (min(a.line_end - a.line_start, b.line_end - b.line_start) + 1)


def test_snippets_are_budgeted(setup) -> None:
    index, embedder, _ = setup
    result = search(index, embedder, "TokenStore", k=1, snippet_lines=5, snippet_chars=200).results[0]
    assert result.snippet.count("\n") < 5 and len(result.snippet) <= 200 and result.truncated


def test_json_shape(setup) -> None:
    index, embedder, _ = setup
    data = search(index, embedder, "getUserToken", k=2).to_json()
    assert set(data) == {"query", "results", "degraded", "stale_files", "notes", "reranked"}
    first = data["results"][0]
    assert {"rel_path", "line_start", "line_end", "location", "symbol", "score", "snippet"} <= set(first)
    json.dumps(data)


def test_find_symbol_exact_prefix_qualified(setup) -> None:
    index, _, _ = setup
    assert [r.symbol for r in find_symbol(index, "getUserToken")] == ["TokenStore.getUserToken"]
    assert find_symbol(index, "getusertoken")[0].symbol_name == "getUserToken"  # case-insensitive
    assert [r.symbol_name for r in find_symbol(index, "Retry")] == ["RetryRequest"]  # prefix
    assert [r.symbol for r in find_symbol(index, "TokenStore.revoke")] == ["TokenStore.revoke"]
    assert find_symbol(index, "Other.revoke") == []
    assert find_symbol(index, "100%_odd") == []  # LIKE wildcards escaped


def test_search_latency_p50_under_200ms(tmp_path: Path) -> None:
    shutil.copytree(SRC, tmp_path / "ken")
    settings = load_settings(env={})
    embedder = FakeEmbedder(profile=get_profile(settings.embed.model), dimension=16)
    index, _ = add_folder(tmp_path, settings, embedder)
    timings = []
    for i in range(50):
        started = time.perf_counter()
        search(index, embedder, f"how are chunks embedded {i}", k=5)
        timings.append(time.perf_counter() - started)
    assert sorted(timings)[25] < 0.2


def test_cli_search_json_and_explain(repo: Path, monkeypatch) -> None:
    monkeypatch.chdir(repo)
    fake = lambda s: FakeEmbedder(profile=get_profile(s.embed.model), dimension=16)  # noqa: E731
    monkeypatch.setattr("ken.cli.commands.add.create_embedder", fake)
    monkeypatch.setattr("ken.cli.commands.search.create_embedder", fake)
    runner = CliRunner()
    assert runner.invoke(app, ["add", "."], catch_exceptions=False).exit_code == 0
    raw = runner.invoke(app, ["search", "getUserToken", "--json"], catch_exceptions=False).output
    assert json.loads(raw)["results"][0]["rel_path"] == "auth/tokens.py"
    explained = runner.invoke(app, ["search", "getUserToken", "--explain", "-k", "2"], catch_exceptions=False)
    assert "keyword #" in explained.output and "exact symbol" in explained.output
    bad = runner.invoke(app, ["search", "x", "--type", "banana"])
    assert bad.exit_code != 0 and "Use one of" in bad.exception.fix


def test_find_symbol_cites_method_lines_inside_whole_class_chunk(setup) -> None:
    index, _, _ = setup
    (hit,) = find_symbol(index, "getUserToken")
    assert (hit.line_start, hit.line_end) == (2, 4) and hit.symbol_type == "method"
    assert hit.snippet.startswith("    def getUserToken") and "revoke" not in hit.snippet


def test_vector_dim_mismatch_degrades_to_keyword(setup) -> None:
    index, _, settings = setup
    wrong = FakeEmbedder(profile=get_profile(settings.embed.model), dimension=7)  # index has 16-dim vectors
    response = search(index, wrong, "getUserToken", k=3)
    assert response.degraded and response.results
    assert any("keyword matches only" in note for note in response.notes)
