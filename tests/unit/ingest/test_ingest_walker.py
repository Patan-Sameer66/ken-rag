from __future__ import annotations

import dataclasses
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from ingest_tree import EXPECTED_INCLUDED, EXPECTED_SKIPS, MAX_FILE_BYTES, all_files, build_tree

from ken.config import Settings, load_settings
from ken.ingest import git
from ken.ingest.read import content_hash
from ken.ingest.walker import walk

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git binary not installed")


def _settings(**ingest: object) -> Settings:
    base = load_settings(None)
    values = {"max_file_bytes": MAX_FILE_BYTES, **ingest}
    return dataclasses.replace(base, ingest=dataclasses.replace(base.ingest, **values))


def _run(root: Path, settings: Settings | None = None) -> tuple[dict[str, object], dict[str, str]]:
    skips: dict[str, str] = {}
    files = {f.rel_path: f for f in walk(root, settings or _settings(), on_skip=skips.__setitem__)}
    return files, skips


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    return build_tree(tmp_path / "proj")


def _assert_expected(root: Path, files: dict[str, object], skips: dict[str, str]) -> None:
    assert set(files) == EXPECTED_INCLUDED
    reasons = {rel: reason.split(":")[0] for rel, reason in skips.items()}
    assert reasons == EXPECTED_SKIPS
    excluded = all_files(root) - EXPECTED_INCLUDED
    for rel in excluded:  # every excluded file is explained by itself or an ancestor dir
        assert rel in skips or any(rel.startswith(d) for d in skips if d.endswith("/")), rel


def test_exact_include_exclude_lists_plain_folder(tree: Path) -> None:
    assert not git.repo_info(tree).is_repo
    files, skips = _run(tree)
    _assert_expected(tree, files, skips)


def test_no_git_binary_mode(tree: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    empty = tree.parent / "empty-bin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    assert git.git_executable() is None
    files, skips = _run(tree)
    _assert_expected(tree, files, skips)


@needs_git
def test_git_repo_mode_same_lists(tree: Path) -> None:
    subprocess.run(["git", "init", "-q", str(tree)], check=True)
    assert git.repo_info(tree).is_repo
    files, skips = _run(tree)
    assert set(files) == EXPECTED_INCLUDED
    assert skips.pop(".git/") == "denied"
    assert {k: v.split(":")[0] for k, v in skips.items()} == EXPECTED_SKIPS


@needs_git
def test_git_ancestor_gitignore_applies_to_subdir_root(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sub = repo / "service"
    sub.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / ".gitignore").write_text("service/skip.py\n", encoding="utf-8")
    (sub / "keep.py").write_text("A = 1\n", encoding="utf-8")
    (sub / "skip.py").write_text("B = 1\n", encoding="utf-8")
    files, skips = _run(sub)
    assert set(files) == {"keep.py"}
    assert skips == {"skip.py": "ignored"}


def test_ken_and_vcs_dirs_always_skipped_even_with_kenignore_negation(tmp_path: Path) -> None:
    root = tmp_path / "proj"
    for rel in (
        ".ken/meta.json.md",
        ".ken/debug.log.md",
        "sub/.ken/cache/notes.md",
        ".git/HEAD.md",
        "sub/deep/.git/config.md",
        "vendor_x/.hg/store.md",
        "a/.svn/entries.md",
        "sub/keep.md",
    ):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# x\n", encoding="utf-8")
    negations = "!.ken/\n!.git/\n!**/.ken/\n!**/.git/\n!.hg/\n!.svn/\n"
    (root / ".kenignore").write_text(negations, encoding="utf-8")
    (root / ".gitignore").write_text("!.ken/\n", encoding="utf-8")
    files, skips = _run(root)
    assert set(files) == {"sub/keep.md"}
    assert {k: v for k, v in skips.items() if v == "denied"} == {
        ".ken/": "denied",
        ".git/": "denied",
        "sub/.ken/": "denied",
        "sub/deep/.git/": "denied",
        "vendor_x/.hg/": "denied",
        "a/.svn/": "denied",
    }


def test_crlf_normalized_and_hash_matches_lf(tree: Path) -> None:
    files, _ = _run(tree)
    win = files["src/windows.py"]
    assert win.text == "def win():\n    return 'crlf'\n"  # type: ignore[attr-defined]
    assert win.content_hash == content_hash("def win():\n    return 'crlf'\n")  # type: ignore[attr-defined]


def test_latin1_decoded(tree: Path) -> None:
    files, _ = _run(tree)
    assert "NAME = 'café'" in files["src/legacy_latin1.py"].text  # type: ignore[attr-defined]


def test_pdf_and_notebook_fields(tree: Path) -> None:
    files, _ = _run(tree)
    pdf = files["docs/two_pages.pdf"]
    nb = files["notebooks/three_cells.ipynb"]
    assert (pdf.kind, len(pdf.pages), pdf.cells) == ("pdf", 2, None)  # type: ignore[attr-defined]
    assert (nb.kind, nb.language, len(nb.cells), nb.pages) == ("notebook", "python", 3, None)  # type: ignore[attr-defined]


def test_source_file_fields(tree: Path) -> None:
    files, _ = _run(tree)
    app = files["src/app.py"]
    assert app.abs_path == (tree / "src" / "app.py").resolve()  # type: ignore[attr-defined]
    assert (app.kind, app.language) == ("code", "python")  # type: ignore[attr-defined]
    assert app.mtime == pytest.approx((tree / "src" / "app.py").stat().st_mtime)  # type: ignore[attr-defined]
    assert "\\" not in "".join(files)


def test_extra_deny_from_settings(tree: Path) -> None:
    files, skips = _run(tree, _settings(extra_deny=("docs/*.md",)))
    assert "docs/guide.md" not in files
    assert skips["docs/guide.md"] == "denied"


def test_priority_order_source_docs_tests_then_mtime(tmp_path: Path) -> None:
    layout = {
        "tests/test_a.py": 500,
        "docs/a.md": 400,
        "src/old.py": 100,
        "src/new.py": 300,
        "examples/demo.py": 600,
        "src/b_test.go": 700,
        "README.md": 50,
    }
    for rel, mtime in layout.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("X = 1\n", encoding="utf-8")
        os.utime(path, (mtime, mtime))
    order = [f.rel_path for f in walk(tmp_path, _settings())]
    assert order == [
        "src/new.py",
        "src/old.py",
        "docs/a.md",
        "README.md",
        "src/b_test.go",
        "examples/demo.py",
        "tests/test_a.py",
    ]


def test_file_growing_past_cap_after_stat_is_skipped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "a.md").write_text("small\n", encoding="utf-8")
    from ken.ingest import walker

    monkeypatch.setattr(walker, "_read_capped", lambda path, cap: None)
    skips: dict[str, str] = {}
    assert list(walk(tmp_path, _settings(), on_skip=skips.__setitem__)) == []
    assert skips == {"a.md": "too large: grew while reading"}


def test_unreadable_file_is_skipped_not_fatal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "a.md").write_text("# a\n", encoding="utf-8")
    (tmp_path / "b.md").write_text("# b\n", encoding="utf-8")
    from ken.ingest import walker

    real = walker._read_capped

    def flaky(path: Path, cap: int) -> bytes | None:
        if path.name == "a.md":
            raise PermissionError("locked")
        return real(path, cap)

    monkeypatch.setattr(walker, "_read_capped", flaky)
    skips: dict[str, str] = {}
    assert [f.rel_path for f in walk(tmp_path, _settings(), on_skip=skips.__setitem__)] == ["b.md"]
    assert skips["a.md"].startswith("unreadable")


def _symlink_tree(tmp_path: Path) -> Path:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.md").write_text("# outside\n", encoding="utf-8")
    root = tmp_path / "root"
    root.mkdir()
    (root / "inside.md").write_text("# in\n", encoding="utf-8")
    (root / ".env").write_text("TOKEN=abc\n", encoding="utf-8")
    try:
        (root / "link.md").symlink_to(outside / "secret.md")
        (root / "linkdir").symlink_to(outside, target_is_directory=True)
        (root / "alias.md").symlink_to(root / "inside.md")
        (root / "notes.md").symlink_to(root / ".env")  # in-root link to a denied file
    except OSError:
        pytest.skip("symlinks not permitted on this host")
    return root


def test_all_symlinks_are_skipped(tmp_path: Path) -> None:
    root = _symlink_tree(tmp_path)
    skips: dict[str, str] = {}
    names = {f.rel_path for f in walk(root, _settings(), on_skip=skips.__setitem__)}
    assert names == {"inside.md"}
    assert skips == {
        ".env": "denied",
        "link.md": "symlink",
        "alias.md": "symlink",
        "notes.md": "symlink",
        "linkdir/": "symlink dir",
    }


def test_dir_resolving_outside_root_is_skipped_even_if_not_flagged_as_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Python < 3.12 has no DirEntry.is_junction(): the realpath check must catch junctions on its own.
    from ken.ingest import walker

    root = _symlink_tree(tmp_path)
    monkeypatch.setattr(walker, "_is_link", lambda entry: False)
    skips: dict[str, str] = {}
    names = {f.rel_path for f in walk(root, _settings(), on_skip=skips.__setitem__)}
    assert "linkdir/secret.md" not in names
    assert skips["linkdir/"] == "outside root"


def test_unexpected_parser_crash_is_skipped_not_fatal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ken.ingest import walker

    (tmp_path / "a.md").write_text("# a\n", encoding="utf-8")
    (tmp_path / "b.md").write_text("# b\n", encoding="utf-8")
    real = walker.parsers.parse

    def crashy(rel: str, data: bytes) -> object:
        if rel == "a.md":
            raise RuntimeError("boom")
        return real(rel, data)

    monkeypatch.setattr(walker.parsers, "parse", crashy)
    skips: dict[str, str] = {}
    assert [f.rel_path for f in walk(tmp_path, _settings(), on_skip=skips.__setitem__)] == ["b.md"]
    assert skips["a.md"].startswith("parse error")


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no FIFOs on this platform")
def test_fifo_is_skipped(tmp_path: Path) -> None:
    os.mkfifo(tmp_path / "pipe.py")  # type: ignore[attr-defined]
    skips: dict[str, str] = {}
    assert list(walk(tmp_path, _settings(), on_skip=skips.__setitem__)) == []
    assert skips == {"pipe.py": "not a regular file"}


def test_root_is_resolved_and_must_be_dir(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("# a\n", encoding="utf-8")
    assert [f.rel_path for f in walk(tmp_path / "." / "", _settings())] == ["a.md"]
    with pytest.raises(NotADirectoryError):
        list(walk(tmp_path / "a.md", _settings()))
