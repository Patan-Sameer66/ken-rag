"""Ignore rules, in order: built-in deny list (absolute) -> junk dirs + nested .gitignore -> .kenignore.

`.kenignore` may re-include (`!pattern`) anything that `.gitignore` or the junk-dir list excluded,
but never a deny-listed (secret-bearing) path. Deny matching is case-insensitive (Windows/macOS).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from pathspec import GitIgnoreSpec

from ken.ingest.filters import is_junk_dir
from ken.ingest.ignore_file import BudgetedSpec, safe_lines
from ken.ingest.ignore_file import load_ignore_file as _load
from ken.ingest.parsers.languages import detect
from ken.log import get_logger

DENY_PATTERNS: tuple[str, ...] = (
    # VCS + ken's own data
    ".git/",
    ".hg/",
    ".svn/",
    ".ken/",
    # secrets / credentials (spec v3 B.8 plus common siblings)
    ".env*",
    "*.pem",
    "*.key",
    "id_rsa*",
    "id_dsa*",
    "id_ecdsa*",
    "id_ed25519*",
    "*.p12",
    "*.pfx",
    "*.jks",
    "*.keystore",
    "*.kdbx",
    ".netrc",
    "_netrc",
    ".pgpass",
    ".pypirc",
    ".npmrc",
    ".htpasswd",
    ".git-credentials",
    ".dockercfg",
    "**/.docker/config.json",
    "kubeconfig",
    "*.kubeconfig",
    "**/.kube/config",
    "**/.aws/credentials",
    "*.ppk",  # PuTTY private keys
    "*.asc",  # ASCII-armored PGP keys (also detached signatures: no loss)
    "*.tfstate",
    "*.tfstate.*",
    "*.tfvars",
    # databases
    "*.sqlite",
    "*.sqlite3",
    "*.db",
)
# Name-only secret patterns: files only, and never source code (code is regex-scanned for keys instead;
# otherwise `secrets.py` or `CredentialsManager.java` would silently vanish from the index).
SECRET_NAME_PATTERNS: tuple[str, ...] = ("credentials*", "secrets.*")
# Only general-purpose languages are exempt; secrets.sh / credentials.ps1 / secrets.sql are usually config.
NAME_DENY_EXEMPT_LANGUAGES = frozenset(
    {
        "python",
        "javascript",
        "typescript",
        "tsx",
        "go",
        "rust",
        "java",
        "c",
        "cpp",
        "ruby",
        "php",
        "csharp",
        "kotlin",
        "swift",
        "scala",
        "dart",
        "elixir",
        "haskell",
        "julia",
        "lua",
        "r",
        "vue",
        "svelte",
    }
)
GITIGNORE = ".gitignore"
KENIGNORE = ".kenignore"
_log = get_logger("ingest.ignore")

_Scoped = tuple[str, BudgetedSpec]  # (base dir POSIX-relative to top, spec)


@dataclass(frozen=True, eq=False)
class IgnoreRules:
    root: Path
    prefix: str  # root relative to the top-most dir whose ignore files apply: "" or "a/b/"
    deny: GitIgnoreSpec
    name_deny: GitIgnoreSpec
    git_specs: tuple[_Scoped, ...]
    ken_specs: tuple[_Scoped, ...]

    @classmethod
    def for_root(
        cls, root: Path, extra_deny: Sequence[str] = (), toplevel: Path | None = None
    ) -> IgnoreRules:
        deny = GitIgnoreSpec.from_lines(p.lower() for p in (*DENY_PATTERNS, *_extra(extra_deny)))
        top, prefix = _top_and_prefix(root, toplevel)
        git_specs: list[_Scoped] = []
        if toplevel is not None:
            exclude = _load(top / ".git" / "info" / "exclude")
            if exclude is not None:
                git_specs.append(("", exclude))
            for base, directory in _ancestors(top, prefix):
                spec = _load(directory / GITIGNORE)
                if spec is not None:
                    git_specs.append((base, spec))
        name_deny = GitIgnoreSpec.from_lines(SECRET_NAME_PATTERNS)
        rules = cls(
            root=root, prefix=prefix, deny=deny, name_deny=name_deny, git_specs=tuple(git_specs), ken_specs=()
        )
        return rules.enter("")

    def enter(self, rel_dir: str) -> IgnoreRules:
        """Rules for files inside `rel_dir` (POSIX, relative to root): adds that dir's ignore files."""
        directory = self.root / rel_dir if rel_dir else self.root
        base = (self.prefix + rel_dir).rstrip("/")
        git_spec = _load(directory / GITIGNORE)
        ken_spec = _load(directory / KENIGNORE)
        if git_spec is None and ken_spec is None:
            return self
        return IgnoreRules(
            root=self.root,
            prefix=self.prefix,
            deny=self.deny,
            name_deny=self.name_deny,
            git_specs=self.git_specs + (((base, git_spec),) if git_spec else ()),
            ken_specs=self.ken_specs + (((base, ken_spec),) if ken_spec else ()),
        )

    def is_denied(self, rel_path: str, is_dir: bool) -> bool:
        lowered = rel_path.lower()
        if self.deny.match_file(lowered + "/" if is_dir else lowered):
            return True
        if is_dir or not self.name_deny.match_file(lowered):
            return False
        detected = detect(rel_path)
        return detected is None or detected[1] not in NAME_DENY_EXEMPT_LANGUAGES

    def is_ignored(self, rel_path: str, is_dir: bool) -> bool:
        if self.is_denied(rel_path, is_dir):
            return True
        full = self.prefix + rel_path
        ken = _decide(self.ken_specs, full, is_dir)
        if ken is not None:
            return ken
        git = _decide(self.git_specs, full, is_dir)
        if git is not None:
            return git
        return is_dir and is_junk_dir(rel_path.rsplit("/", 1)[-1])


def _decide(specs: Iterable[_Scoped], full: str, is_dir: bool) -> bool | None:
    """Last matching spec wins (deeper ignore files are appended later). None = no opinion."""
    result: bool | None = None
    for base, spec in specs:
        if base and not full.startswith(base + "/"):
            continue
        sub = full[len(base) + 1 :] if base else full
        verdict = spec.check(sub + "/" if is_dir else sub)
        if verdict is not None:
            result = verdict
    return result


def _top_and_prefix(root: Path, toplevel: Path | None) -> tuple[Path, str]:
    if toplevel is None:
        return root, ""
    try:
        rel = root.resolve().relative_to(toplevel.resolve()).as_posix()
    except ValueError:
        return root, ""
    return toplevel, "" if rel == "." else rel + "/"


def _ancestors(top: Path, prefix: str) -> list[tuple[str, Path]]:
    """Dirs from `top` down to (excluding) root, with their base relative to top."""
    parts = [p for p in prefix.split("/") if p]
    return [("/".join(parts[:i]), top.joinpath(*parts[:i])) for i in range(len(parts))]


def _extra(extra_deny: Sequence[str]) -> list[str]:
    """User deny patterns; `!` negations are rejected so they cannot re-enable built-in denies."""
    positive = []
    for pattern in extra_deny:
        if pattern.lstrip().startswith("!"):
            _log.warning("ingest.extra_deny: negation %r ignored (deny list can only grow)", pattern)
        else:
            positive.append(pattern)
    return safe_lines(positive, "ingest.extra_deny")
