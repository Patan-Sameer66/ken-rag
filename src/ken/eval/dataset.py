"""Eval dataset: a pinned repo + questions mapped to the file (and symbol) that answers them.

```yaml
name: fastapi-retrieval
repo_url: https://github.com/fastapi/fastapi   # or repo_path: ./some/local/checkout
commit: 0a1b2c3...                              # required with repo_url (reproducible numbers)
questions:
  - id: q1
    text: where are request bodies validated?
    type: conceptual          # conceptual | identifier | cross_file | docs
    expected:
      - file: fastapi/routing.py
        symbol: request_body_to_args   # optional
```
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from ken.errors import ConfigError

QUESTION_TYPES = ("conceptual", "identifier", "cross_file", "docs")


@dataclass(frozen=True)
class Expected:
    file: str
    symbol: str | None = None


@dataclass(frozen=True)
class Question:
    id: str
    text: str
    type: str
    expected: tuple[Expected, ...]


@dataclass(frozen=True)
class Dataset:
    name: str
    questions: tuple[Question, ...]
    repo_url: str | None = None
    commit: str | None = None
    repo_path: Path | None = None


def load_dataset(path: Path) -> Dataset:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"Cannot read eval dataset {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: dataset must be a mapping.")
    repo_path = raw.get("repo_path")
    resolved = (path.parent / repo_path).resolve() if repo_path else None
    if not resolved and not (raw.get("repo_url") and raw.get("commit")):
        raise ConfigError(f"{path}: give `repo_path`, or `repo_url` + pinned `commit`.")
    questions = tuple(_question(q, i, path) for i, q in enumerate(raw.get("questions") or [], start=1))
    if not questions:
        raise ConfigError(f"{path}: no questions.")
    if len({q.id for q in questions}) != len(questions):
        raise ConfigError(f"{path}: question ids must be unique.")
    return Dataset(
        name=str(raw.get("name") or path.stem),
        questions=questions,
        repo_url=raw.get("repo_url"),
        commit=raw.get("commit"),
        repo_path=resolved,
    )


def _question(raw: object, number: int, path: Path) -> Question:
    if not isinstance(raw, dict) or not raw.get("text") or not raw.get("expected"):
        raise ConfigError(f"{path}: question #{number} needs `text` and `expected`.")
    kind = raw.get("type", "conceptual")
    if kind not in QUESTION_TYPES:
        raise ConfigError(f"{path}: question #{number} type must be one of {QUESTION_TYPES}.")
    expected = tuple(
        Expected(file=str(e["file"]).replace("\\", "/"), symbol=e.get("symbol"))
        for e in raw["expected"]
        if isinstance(e, dict) and e.get("file")
    )
    if not expected:
        raise ConfigError(f"{path}: question #{number} has no valid `expected` entries.")
    return Question(id=str(raw.get("id") or f"q{number}"), text=str(raw["text"]), type=kind, expected=expected)
