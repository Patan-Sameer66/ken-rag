from __future__ import annotations

from pathlib import Path

import pytest

from ken.ingest.ignore import IgnoreRules


def _rules(root: Path, extra: tuple[str, ...] = ()) -> IgnoreRules:
    return IgnoreRules.for_root(root, extra_deny=extra)


@pytest.mark.parametrize(
    "rel",
    [
        ".env",
        ".env.local",
        "config/.env.production",
        "certs/server.pem",
        "server.key",
        "id_rsa",
        "keys/id_rsa.pub",
        "id_ed25519",
        "store.p12",
        "store.pfx",
        "credentials.json",
        "aws/credentials",
        "secrets.yaml",
        "data.sqlite",
        "app.db",
        ".netrc",
        ".npmrc",
        "terraform.tfstate",
    ],
)
def test_deny_list(tmp_path: Path, rel: str) -> None:
    assert _rules(tmp_path).is_ignored(rel, is_dir=False)


@pytest.mark.parametrize("rel", [".git", ".ken", "a/.git", "node_modules", "pkg/node_modules", ".venv"])
def test_denied_dirs(tmp_path: Path, rel: str) -> None:
    assert _rules(tmp_path).is_ignored(rel, is_dir=True)


@pytest.mark.parametrize("rel", ["main.py", "docs/readme.md", "keys.py", "environment.md", "secret_sauce.py"])
def test_normal_files_pass(tmp_path: Path, rel: str) -> None:
    assert not _rules(tmp_path).is_ignored(rel, is_dir=False)


@pytest.mark.parametrize(
    "rel", ["src/ken/ingest/secrets.py", "auth/CredentialsManager.java", "credentials_test.go", "secrets.ts"]
)
def test_secret_name_patterns_spare_source_code(tmp_path: Path, rel: str) -> None:
    # code is still regex-scanned for keys; only config-like files are denied by name
    assert not _rules(tmp_path).is_ignored(rel, is_dir=False)


@pytest.mark.parametrize(
    "rel", ["credentials", "credentials.yml", "SECRETS.YAML", "secrets.md", "Credentials.txt"]
)
def test_secret_name_patterns_still_deny_non_code(tmp_path: Path, rel: str) -> None:
    assert _rules(tmp_path).is_denied(rel, is_dir=False)


def test_secret_name_patterns_do_not_deny_dirs(tmp_path: Path) -> None:
    assert not _rules(tmp_path).is_ignored("src/auth/credentials", is_dir=True)


def test_deny_is_case_insensitive(tmp_path: Path) -> None:
    rules = _rules(tmp_path)
    assert rules.is_denied(".ENV", is_dir=False)
    assert rules.is_denied("keys/ID_RSA", is_dir=False)
    assert rules.is_denied("Server.PEM", is_dir=False)


def test_extra_deny(tmp_path: Path) -> None:
    assert _rules(tmp_path, ("*.csv",)).is_ignored("data/x.csv", is_dir=False)


def test_root_gitignore_and_negation(tmp_path: Path) -> None:
    (tmp_path / ".gitignore").write_text("*.log\n!keep.log\nbuild/\n", encoding="utf-8")
    rules = _rules(tmp_path)
    assert rules.is_ignored("x.log", is_dir=False)
    assert rules.is_ignored("sub/x.log", is_dir=False)
    assert not rules.is_ignored("keep.log", is_dir=False)
    assert rules.is_ignored("build", is_dir=True)
    assert not rules.is_ignored("build", is_dir=False)  # dir-only pattern


def test_nested_gitignore_is_relative_to_its_dir(tmp_path: Path) -> None:
    (tmp_path / ".gitignore").write_text("*.tmp\n", encoding="utf-8")
    sub = tmp_path / "pkg"
    sub.mkdir()
    (sub / ".gitignore").write_text("/local.txt\n!important.tmp\n", encoding="utf-8")
    rules = _rules(tmp_path).enter("pkg")
    assert rules.is_ignored("pkg/local.txt", is_dir=False)
    assert not rules.is_ignored("local.txt", is_dir=False)  # anchored to pkg/
    assert not rules.is_ignored("pkg/important.tmp", is_dir=False)  # deeper file wins
    assert rules.is_ignored("pkg/other.tmp", is_dir=False)
    assert rules.is_ignored("x.tmp", is_dir=False)


def test_enter_returns_new_rules(tmp_path: Path) -> None:
    sub = tmp_path / "pkg"
    sub.mkdir()
    (sub / ".gitignore").write_text("*.txt\n", encoding="utf-8")
    base = _rules(tmp_path)
    child = base.enter("pkg")
    assert child is not base
    assert not base.is_ignored("pkg/a.txt", is_dir=False)
    assert child.is_ignored("pkg/a.txt", is_dir=False)


def test_kenignore_overrides_gitignore(tmp_path: Path) -> None:
    (tmp_path / ".gitignore").write_text("generated/\n*.out\n", encoding="utf-8")
    (tmp_path / ".kenignore").write_text("!generated/\n!report.out\nnotes/\n", encoding="utf-8")
    rules = _rules(tmp_path)
    assert not rules.is_ignored("generated", is_dir=True)
    assert not rules.is_ignored("report.out", is_dir=False)
    assert rules.is_ignored("other.out", is_dir=False)
    assert rules.is_ignored("notes", is_dir=True)


def test_kenignore_cannot_unignore_deny_list(tmp_path: Path) -> None:
    (tmp_path / ".kenignore").write_text("!.env\n!id_rsa\n", encoding="utf-8")
    rules = _rules(tmp_path)
    assert rules.is_ignored(".env", is_dir=False)
    assert rules.is_ignored("id_rsa", is_dir=False)


def test_ancestor_gitignore_between_toplevel_and_root(tmp_path: Path) -> None:
    (tmp_path / ".gitignore").write_text("proj/skip.md\n*.bak\n", encoding="utf-8")
    root = tmp_path / "proj"
    root.mkdir()
    rules = IgnoreRules.for_root(root, extra_deny=(), toplevel=tmp_path)
    assert rules.is_ignored("skip.md", is_dir=False)
    assert rules.is_ignored("a.bak", is_dir=False)
    assert not rules.is_ignored("keep.md", is_dir=False)


def test_unreadable_ignore_file_is_skipped(tmp_path: Path) -> None:
    (tmp_path / ".gitignore").write_bytes(b"\xff\xfe*.log\n")
    rules = _rules(tmp_path)  # must not raise
    assert not rules.is_ignored("a.py", is_dir=False)


# --- hardening (security review) ---


def test_pathological_patterns_are_dropped(tmp_path: Path) -> None:
    lines = ["a/**/" * 4 + "z", "*a*a*b", "x" * 600, "*.log"]
    (tmp_path / ".gitignore").write_text("\n".join(lines) + "\n", encoding="utf-8")
    rules = _rules(tmp_path)
    assert rules.is_ignored("x.log", is_dir=False)  # sane line kept
    assert not rules.is_ignored("a/a/a/a/z", is_dir=False)  # 4x ** dropped
    assert not rules.is_ignored("aab", is_dir=False)  # 3 stars in one segment dropped


@pytest.mark.parametrize(
    ("line", "safe"),
    [
        ("**/" + "*a*/" * 3 + "**", False),  # 5 wildcard segments
        ("**/*a*/*b*/**", False),  # 8 stars
        ("**/*a*/b/**", True),
        ("*a*/*a*/*a*/", False),  # review #3 bypass: L^3 on 3x255-char names
        ("*a*/*b*", False),  # at most one multi-star segment per line
        ("*a*/b*/*c", True),
        ("*a*/*b*/*c*/*d*", False),  # 8 stars
        ("**/build/**/*.o", True),
        ("[abc]*/?x/*.py/**", True),
    ],
)
def test_is_safe_pattern(line: str, safe: bool) -> None:
    from ken.ingest.ignore_file import is_safe_pattern

    assert is_safe_pattern(line) is safe


def test_common_patterns_still_allowed(tmp_path: Path) -> None:
    (tmp_path / ".gitignore").write_text("**/build/**/*.o\n*.min.*\n**/tmp/**\n", encoding="utf-8")
    rules = _rules(tmp_path)
    assert rules.is_ignored("a/build/x/y.o", is_dir=False)
    assert rules.is_ignored("app.min.js", is_dir=False)
    assert rules.is_ignored("q/tmp/z.py", is_dir=False)


def test_oversized_ignore_file_is_skipped(tmp_path: Path) -> None:
    (tmp_path / ".gitignore").write_text("*.py\n" + "#" * 70_000 + "\n", encoding="utf-8")
    assert not _rules(tmp_path).is_ignored("a.py", is_dir=False)


def test_malicious_gitignore_cannot_stall_matching(tmp_path: Path) -> None:
    import time

    evil = ["a/**/" * n + "z" for n in range(4, 20)] + ["*a" * n + "b" for n in range(3, 20)]
    evil += ["**/" + "*a*/" * n + "**" for n in range(3, 12)]  # review #2 bypass: many 2-star segments
    (tmp_path / ".gitignore").write_text("\n".join(evil) + "\n", encoding="utf-8")
    rules = _rules(tmp_path)
    started = time.perf_counter()
    for depth in range(1, 40):
        rules.is_ignored("a/" * depth + "a" * 200, is_dir=False)
        rules.is_ignored("/".join(["a" * 20] * depth), is_dir=False)
    assert time.perf_counter() - started < 1.0


def test_extra_deny_negation_cannot_unblock_builtin(tmp_path: Path) -> None:
    rules = _rules(tmp_path, ("!.env", "!id_rsa", "*.csv"))
    assert rules.is_denied(".env", is_dir=False)
    assert rules.is_denied("id_rsa", is_dir=False)
    assert rules.is_denied("x.csv", is_dir=False)


@pytest.mark.parametrize("rel", ["secrets.sh", "credentials.ps1", "secrets.sql", "credentials.bash"])
def test_secret_names_in_script_languages_are_denied(tmp_path: Path, rel: str) -> None:
    assert _rules(tmp_path).is_denied(rel, is_dir=False)


def test_ignore_file_exceeding_time_budget_is_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ken.ingest import ignore_file

    (tmp_path / ".gitignore").write_text("*.log\n", encoding="utf-8")
    rules = _rules(tmp_path)
    assert rules.is_ignored("a.log", is_dir=False)
    monkeypatch.setattr(ignore_file, "SPEC_TIME_BUDGET_S", 0.0)
    rules.is_ignored("b.log", is_dir=False)  # spends > 0 s -> spec disabled
    assert not rules.is_ignored("c.log", is_dir=False)
    assert rules.is_denied(".env", is_dir=False)  # built-in deny list is never budgeted


def test_long_names_with_wildcard_lines_stay_fast(tmp_path: Path) -> None:
    import time

    lines = ["*a*/*a*/*a*/", "*a*/a*/*a", "**/a*/*[a-z]*/**/?", "*?*/?*/*?"] * 500
    (tmp_path / ".gitignore").write_text("\n".join(lines) + "\n", encoding="utf-8")
    rules = _rules(tmp_path)
    started = time.perf_counter()
    for k in range(1, 6):
        for _ in range(20):
            rules.is_ignored("/".join(["a" * 255] * k), is_dir=False)
    assert time.perf_counter() - started < 8.0  # bounded by per-file budget, not by attacker input


@pytest.mark.parametrize(
    "rel",
    [
        ".git-credentials",
        "home/.git-credentials",
        "keys/server.ppk",
        ".dockercfg",
        ".docker/config.json",
        "ops/.docker/config.json",
        "kubeconfig",
        "deploy/prod.kubeconfig",
        ".kube/config",
        "infra/.kube/config",
        ".aws/credentials",
        "x/.aws/credentials",
        ".netrc",
        "_netrc",
        ".pgpass",
        "keys/private.asc",
        "KEYS/Private.ASC",
        ".Git-Credentials",
    ],
)
def test_credential_files_are_denied(tmp_path: Path, rel: str) -> None:
    rules = _rules(tmp_path)
    assert rules.is_denied(rel, is_dir=False)
    assert rules.is_ignored(rel, is_dir=False)


@pytest.mark.parametrize("rel", ["docker/config.json", "kube/config.py", "config.json", "docs/kube.md"])
def test_credential_lookalikes_pass(tmp_path: Path, rel: str) -> None:
    assert not _rules(tmp_path).is_ignored(rel, is_dir=False)
