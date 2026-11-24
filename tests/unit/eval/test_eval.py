from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from fakes import FakeEmbedder
from ken.cli.commands.eval_cmd import build_configs
from ken.config import load_settings
from ken.errors import ConfigError
from ken.eval.baselines import grep_ranking, keywords
from ken.eval.dataset import Expected, Question, load_dataset
from ken.eval.metrics import file_ranking, first_hit_rank, score
from ken.eval.report import to_markdown, write_report
from ken.eval.runner import EvalConfig, run_eval
from ken.models.profiles import get_profile


def q(qid: str, file: str, symbol: str | None = None, kind: str = "conceptual") -> Question:
    return Question(qid, f"question {qid}", kind, (Expected(file, symbol),))


# -- metrics on toy rankings ----------------------------------------------------------------------


def test_first_hit_rank_file_and_symbol_level() -> None:
    ranking = [("a.py", "Other.x"), ("b.py", "Store.get"), ("b.py", None)]
    assert first_hit_rank(ranking, q("1", "b.py"), symbol_level=False) == 2
    assert first_hit_rank(ranking, q("1", "b.py", "get"), symbol_level=True) == 2
    assert first_hit_rank(ranking, q("1", "b.py", "Store.get"), symbol_level=True) == 2
    assert first_hit_rank(ranking, q("1", "b.py", "missing"), symbol_level=True) is None
    assert first_hit_rank(ranking, q("1", "c.py"), symbol_level=False) is None


def test_scores_known_values() -> None:
    s = score([1, 3, 6, None])
    assert s.recall_at_5 == 0.5 and s.recall_at_10 == 0.75
    assert s.mrr == pytest.approx((1 + 1 / 3 + 1 / 6) / 4)
    assert score([]).n == 0


def test_file_ranking_collapses_duplicates() -> None:
    assert file_ranking([("a", "x"), ("a", "y"), ("b", None)]) == [("a", None), ("b", None)]


# -- dataset -------------------------------------------------------------------------------------


def write_yaml(path: Path, data: dict) -> Path:
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_dataset_validation(tmp_path: Path) -> None:
    one = [{"text": "x", "expected": [{"file": "a"}]}]
    with pytest.raises(ConfigError, match="repo_path"):
        load_dataset(write_yaml(tmp_path / "a.yaml", {"questions": one}))
    with pytest.raises(ConfigError, match="pinned `commit`"):
        load_dataset(write_yaml(tmp_path / "b.yaml", {"repo_url": "https://x", "questions": one}))
    weird = [{"text": "x", "type": "weird", "expected": [{"file": "a"}]}]
    with pytest.raises(ConfigError, match="type must be"):
        load_dataset(write_yaml(tmp_path / "c.yaml", {"repo_path": ".", "questions": weird}))
    good = [{"id": "q1", "text": "where?", "expected": [{"file": "pkg\\a.py", "symbol": "f"}]}]
    ok = load_dataset(write_yaml(tmp_path / "d.yaml", {"repo_path": ".", "questions": good}))
    assert ok.questions[0].expected[0] == Expected("pkg/a.py", "f") and ok.repo_path == tmp_path.resolve()


# -- baseline ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "override",
    [
        {"name": "/etc/evil"},
        {"name": "../../escape"},
        {"commit": "--upload-pack=touch /tmp/pwned"},
        {"commit": 1234567},
        {"repo_url": "-oProxyCommand=evil"},
    ],
)
def test_dataset_rejects_unsafe_values(tmp_path: Path, override: dict) -> None:
    good = [{"text": "where?", "expected": [{"file": "a.py"}]}]
    data = {"name": "ok", "repo_url": "https://example.com/r.git", "commit": "abcdef1", "questions": good}
    with pytest.raises(ConfigError, match="invalid"):
        load_dataset(write_yaml(tmp_path / "x.yaml", {**data, **override}))


def test_keywords_drop_stopwords() -> None:
    assert keywords("where are retries handled in the client?") == ["retries", "client"]


def test_grep_ranking_python_fallback(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("ken.eval.baselines.find_executable", lambda name: None)
    (tmp_path / "a.py").write_text("retries retries retries\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("retries once\n", encoding="utf-8")
    assert grep_ranking(tmp_path, load_settings(env={}), "how are retries done") == [("a.py", None), ("b.py", None)]


# -- end to end on a fixture repo ----------------------------------------------------------------


@pytest.fixture
def fixture_dataset(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "net").mkdir(parents=True)
    (repo / "net" / "retry.py").write_text(
        "def with_retries(fn, attempts=3):\n    '''Retry a failing HTTP call.'''\n    return fn()\n", encoding="utf-8"
    )
    (repo / "auth.py").write_text("def verify_session(token):\n    return bool(token)\n", encoding="utf-8")
    (repo / "README.md").write_text("# Demo\n\nThis project retries HTTP calls.\n", encoding="utf-8")
    questions = [
        {"id": "q1", "text": "with_retries", "type": "identifier",
         "expected": [{"file": "net/retry.py", "symbol": "with_retries"}]},
        {"id": "q2", "text": "verify_session", "type": "identifier", "expected": [{"file": "auth.py"}]},
        {"id": "q3", "text": "what does this project do", "type": "docs", "expected": [{"file": "README.md"}]},
        {"id": "q4", "text": "retry failing HTTP call", "type": "conceptual", "expected": [{"file": "net/retry.py"}]},
        {"id": "q5", "text": "session token check", "type": "conceptual", "expected": [{"file": "auth.py"}]},
    ]  # fmt: skip
    return write_yaml(tmp_path / "toy.yaml", {"name": "toy", "repo_path": "repo", "questions": questions})


def test_run_eval_end_to_end(fixture_dataset: Path, tmp_path: Path) -> None:
    settings = load_settings(env={})
    configs = build_configs([settings.embed.model], ["hybrid", "vector", "fts", "grep"], ["treesitter"], [True])
    run = run_eval(
        load_dataset(fixture_dataset),
        settings,
        configs,
        embedder_factory=lambda s: FakeEmbedder(profile=get_profile(s.embed.model), dimension=8),
        cache_dir=tmp_path / "cache",
    )
    by_mode = {r.config.mode: r for r in run.results}
    assert set(by_mode) == {"hybrid", "vector", "fts", "grep"} and run.questions == 5
    assert by_mode["fts"].file_scores.recall_at_5 >= 0.6  # identifiers + keywords found
    assert by_mode["hybrid"].file_scores.recall_at_5 >= by_mode["vector"].file_scores.recall_at_5
    assert by_mode["hybrid"].build_seconds is not None and by_mode["grep"].build_seconds is None
    assert not (tmp_path / "repo" / ".ken").exists()  # never writes into the evaluated repo
    md = to_markdown(run)
    assert "| config | Recall@5" in md and "ripgrep baseline" in md
    out_md, out_json = write_report(run, tmp_path / "results", "test")
    assert out_md.is_file() and out_json.is_file()


def test_build_configs_matrix() -> None:
    configs = build_configs(["a", "b"], ["hybrid", "grep"], ["treesitter", "window"], [True, False])
    assert len(configs) == 2 * 2 * 2 + 1
    assert EvalConfig("-", "grep") in configs


def test_build_configs_rerank_only_for_hybrid() -> None:
    configs = build_configs(["a"], ["hybrid", "vector"], ["treesitter"], [True], [False, True])
    assert [(c.mode, c.rerank) for c in configs] == [("hybrid", False), ("hybrid", True), ("vector", False)]
    assert configs[1].label.endswith("· rerank")
