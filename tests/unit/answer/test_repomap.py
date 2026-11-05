from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from fakes import FakeEmbedder
from ken.answer.context import count_tokens
from ken.answer.repomap import HEADER, _File, build_repo_map, render_repo_map
from ken.config import load_settings
from ken.models.profiles import get_profile
from ken.store.indexer import add_folder

SRC = Path(__file__).resolve().parents[3] / "src" / "ken"


@pytest.fixture(scope="module")
def ken_index(tmp_path_factory: pytest.TempPathFactory):
    root = tmp_path_factory.mktemp("kenrepo")
    shutil.copytree(SRC, root / "ken", ignore=shutil.ignore_patterns("__pycache__"))
    mp = pytest.MonkeyPatch()
    mp.setenv("GIT_CEILING_DIRECTORIES", str(root.parent))
    settings = load_settings(env={})
    index, _ = add_folder(root, settings, FakeEmbedder(profile=get_profile(settings.embed.model)))
    yield index
    mp.undo()


@pytest.mark.parametrize("budget", [0, 40, 200, 800, 3000, 100_000])
def test_repo_map_under_budget_for_this_repo(ken_index, budget: int) -> None:
    text = build_repo_map(ken_index, budget)
    assert count_tokens(text) <= budget
    if budget >= 40:
        assert text.startswith(HEADER)


def test_full_map_has_symbols_and_degrades(ken_index) -> None:
    full = build_repo_map(ken_index, 100_000)
    assert "config.py: " in full and "load_settings" in full
    small = build_repo_map(ken_index, 200)
    assert "more files" in small


def test_degradation_keeps_source_before_tests() -> None:
    files = [
        _File("src/app.py", "code", ("main", "run")),
        _File("tests/test_app.py", "code", ("test_main",)),
        _File("docs/guide.md", "prose", ("Guide",)),
    ]
    expected = f"{HEADER}\nsrc/\n  app.py\n… 2 more files"
    text = render_repo_map(files, count_tokens(expected))
    assert text == expected
