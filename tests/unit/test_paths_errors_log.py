from __future__ import annotations

import logging
from pathlib import Path

from ken import log
from ken.errors import EmbedderMismatch, KenError, ModelNotPulled, NoIndex
from ken.paths import find_project_root


def test_find_project_root_walks_up(project: Path) -> None:
    nested = project / "a" / "b"
    nested.mkdir(parents=True)
    assert find_project_root(nested) == project.resolve()


def test_find_project_root_none(tmp_path: Path) -> None:
    assert find_project_root(tmp_path) is None


def test_nearest_index_wins(project: Path) -> None:
    inner = project / "pkg"
    (inner / ".ken").mkdir(parents=True)
    (inner / ".ken" / "meta.json").write_text("{}", encoding="utf-8")
    (inner / "src").mkdir()
    assert find_project_root(inner / "src") == inner.resolve()


def test_bare_ken_dir_without_marker_is_ignored(tmp_path: Path) -> None:
    (tmp_path / ".ken" / "lancedb").mkdir(parents=True)  # e.g. a foreign ~/.ken
    (tmp_path / "repo").mkdir()
    assert find_project_root(tmp_path / "repo") is None


def test_errors_carry_fix_text() -> None:
    assert "ollama pull qwen2.5:3b" in ModelNotPulled("qwen2.5:3b").fix
    assert "ken reindex" in EmbedderMismatch("a", "b").fix
    assert "ken add ." in NoIndex("no index").fix
    assert str(KenError("boom", "do x")) == "boom\n  → do x"
    assert str(KenError("boom")) == "boom"


def test_query_text_redacted_by_default(project: Path) -> None:
    log.configure(debug=True, debug_queries=False, project_root=project)
    logger = log.get_logger("t")
    log.log_query(logger, "secret question")
    _flush()
    text = (project / ".ken" / "debug.log").read_text(encoding="utf-8")
    assert "secret question" not in text
    assert "redacted" in text


def test_query_text_logged_when_opted_in(project: Path) -> None:
    log.configure(debug=True, debug_queries=True, project_root=project)
    log.log_query(log.get_logger("t"), "visible question")
    _flush()
    assert "visible question" in (project / ".ken" / "debug.log").read_text(encoding="utf-8")


def test_no_debug_writes_no_log(project: Path) -> None:
    log.configure(debug=False, project_root=project)
    log.get_logger("t").error("x")
    assert not (project / ".ken" / "debug.log").exists()


def test_stdout_safe_console_uses_stderr() -> None:
    log.configure(stdout_safe=True)
    assert log.console().stderr is True
    log.configure(stdout_safe=False)
    assert log.console().stderr is False


def _flush() -> None:
    for handler in logging.getLogger(log.LOGGER_NAME).handlers:
        handler.flush()
