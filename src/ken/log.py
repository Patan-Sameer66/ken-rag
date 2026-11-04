"""Logging + console setup. In MCP mode stdout belongs to the protocol, so all output goes to stderr."""

from __future__ import annotations

import logging
from pathlib import Path

from rich.console import Console

from ken.paths import ken_dir

LOGGER_NAME = "ken"
DEBUG_LOG_NAME = "debug.log"

_state: dict[str, object] = {"console": Console(), "debug_queries": False}


def configure(
    *,
    debug: bool = False,
    debug_queries: bool = False,
    project_root: Path | None = None,
    stdout_safe: bool = False,
) -> None:
    """Configure the ken logger and console. Safe to call more than once."""
    _state["console"] = Console(stderr=stdout_safe)
    _state["debug_queries"] = debug and debug_queries
    logger = logging.getLogger(LOGGER_NAME)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    logger.propagate = False
    if not debug or project_root is None:
        logger.addHandler(logging.NullHandler())
        logger.setLevel(logging.WARNING)
        return
    log_dir = ken_dir(project_root)
    log_dir.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(log_dir / DEBUG_LOG_NAME, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"{LOGGER_NAME}.{name}")


def console() -> Console:
    """The console for user-facing output (stderr in MCP mode)."""
    return _state["console"]  # type: ignore[return-value]


def log_query(logger: logging.Logger, query: str) -> None:
    """Query text is private: only logged with --debug --debug-queries."""
    if _state["debug_queries"]:
        logger.debug("query: %s", query)
    else:
        logger.debug("query: <redacted, %d chars>", len(query))
