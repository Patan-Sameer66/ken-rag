"""Read-only tools for the agentic `ken ask` loop: search, find_symbol, read_lines, grep.

Everything is served from the INDEX (already filtered for ignore rules and secrets) and re-checked with
the serve-time guard — no tool reads arbitrary files from disk, so `../../etc/passwd`, ignored files and
unindexed files are unreachable by construction. Tools never raise: failures come back as text the
model can act on. Every result is registered as a numbered source for citation.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from typing import Any

from ken.answer.citations import Source
from ken.answer.context import FileView, count_tokens
from ken.config import Settings
from ken.errors import KenError
from ken.ingest.secrets import scan_secrets
from ken.mcp.guard import ServeGuard
from ken.models.embedder import Embedder
from ken.models.llm import ToolCall, ToolSpec
from ken.search.hybrid import search
from ken.search.symbols import find_symbol
from ken.search.types import SearchResult
from ken.store.db import Index, sql_string

MAX_READ_LINES = 200
MAX_GREP_MATCHES = 40
MAX_ARG_CHARS = 300
TOOL_K = 5
_DRIVE = re.compile(r"^[A-Za-z]:")

_STR = {"type": "string"}
_INT = {"type": "integer"}
SPECS = (
    ToolSpec("search", "Semantic + keyword search over the project. Use first, with a description of what "
             "you need.", {"type": "object", "properties": {"query": _STR}, "required": ["query"]}),
    ToolSpec("find_symbol", "Find where a function/class/method is defined by exact name (or Parent.name).",
             {"type": "object", "properties": {"name": _STR}, "required": ["name"]}),
    ToolSpec("read_lines", f"Read lines of an indexed file (max {MAX_READ_LINES} per call). Paths are relative "
             "to the project root, as shown in sources.",
             {"type": "object", "properties": {"path": _STR, "start": _INT, "end": _INT}, "required": ["path"]}),
    ToolSpec("grep", "Find a literal string (case-insensitive) in indexed files. For exact text only.",
             {"type": "object", "properties": {"text": _STR, "path_prefix": _STR}, "required": ["text"]}),
)  # fmt: skip


class ToolBox:
    def __init__(self, index: Index, embedder: Embedder | None, settings: Settings, max_output_tokens: int) -> None:
        self.index, self.embedder, self.settings = index, embedder, settings
        self.max_output_tokens = max(200, max_output_tokens)
        self.sources: list[Source] = []
        self._guard = ServeGuard.for_root(index.root, settings)
        self._files: dict[str, FileView] = {}
        self._handlers: dict[str, Callable[[Mapping[str, Any]], str]] = {
            "search": self._search,
            "find_symbol": self._find_symbol,
            "read_lines": self._read_lines,
            "grep": self._grep,
        }

    def call(self, call: ToolCall) -> str:
        handler = self._handlers.get(call.name)
        if handler is None:
            return f"error: unknown tool '{call.name}'. Available: {', '.join(self._handlers)}."
        try:
            return self._cap(handler(call.arguments))
        except KenError as exc:
            return f"error: {exc.message}"
        except (ValueError, TypeError) as exc:
            return f"error: bad arguments for {call.name}: {exc}"

    # -- tools ----------------------------------------------------------------------------------

    def _search(self, args: Mapping[str, Any]) -> str:
        query = _text(args, "query")
        response = search(self.index, self.embedder, query, k=TOOL_K, config=self.settings.search)
        return self._results(response.results, f"No results for {query!r}.")

    def _find_symbol(self, args: Mapping[str, Any]) -> str:
        name = _text(args, "name")
        return self._results(find_symbol(self.index, name, limit=TOOL_K), f"No definition named {name!r}.")

    def _read_lines(self, args: Mapping[str, Any]) -> str:
        rel = self._checked_path(_text(args, "path"))
        view = self._view(rel)
        if not view.lines:
            return f"error: {rel} has no indexed text."
        first, last = min(view.lines), max(view.lines)
        start = max(first, _int(args, "start", first))
        end = min(last, _int(args, "end", start + MAX_READ_LINES - 1), start + MAX_READ_LINES - 1)
        if end < start:
            return f"error: {rel} has lines {first}-{last}."
        body = "\n".join(view.lines.get(n, "") for n in range(start, end + 1))
        if scan_secrets(body):
            return f"error: lines {start}-{end} of {rel} are withheld (they look like credentials)."
        return self._register(f"{rel}:{start}-{end}", None, body)

    def _grep(self, args: Mapping[str, Any]) -> str:
        needle = _text(args, "text").lower()
        prefix = (args.get("path_prefix") or "").strip().lstrip("./")
        where = f"lower(text) LIKE {sql_string('%' + _escape_like(needle) + '%')}"
        rows = self.index.table.search().where(where).select(["rel_path", "text", "line_start"]).limit(500).to_list()
        hits: dict[str, dict[int, str]] = {}
        for row in sorted(rows, key=lambda r: (r["rel_path"], r["line_start"])):
            if (prefix and not row["rel_path"].startswith(prefix)) or not self._guard.path_allowed(row["rel_path"]):
                continue
            for offset, line in enumerate(row["text"].split("\n")):
                if needle in line.lower():
                    hits.setdefault(row["rel_path"], {})[row["line_start"] + offset] = line
        if not hits:
            return f"No indexed line contains {needle!r}."
        parts, count = [], 0
        for rel, lines in hits.items():
            numbers = sorted(lines)[: MAX_GREP_MATCHES - count]
            count += len(numbers)
            body = "\n".join(f"{n}: {lines[n]}" for n in numbers)
            parts.append(self._register(f"{rel}:{numbers[0]}-{numbers[-1]}", None, body))
            if count >= MAX_GREP_MATCHES:
                break
        return "\n\n".join(parts)

    # -- helpers --------------------------------------------------------------------------------

    def _results(self, results: tuple[SearchResult, ...] | list[SearchResult], empty: str) -> str:
        kept, _ = self._guard.filter(list(results))
        if not kept:
            return empty
        return "\n\n".join(self._register(r.location, r.symbol, r.snippet) for r in kept)

    def _register(self, location: str, symbol: str | None, body: str) -> str:
        existing = next((s for s in self.sources if s.location == location and s.symbol == symbol), None)
        source = existing or Source(number=len(self.sources) + 1, location=location, symbol=symbol, body=body)
        if existing is None:
            self.sources.append(source)
        head = f"[{source.number}] {location}" + (f" · {symbol}" if symbol else "")
        return f"{head}\n```\n{body}\n```"

    def _checked_path(self, raw: str) -> str:
        rel = raw.replace("\\", "/").strip()
        while rel.startswith("./"):
            rel = rel[2:]
        parts = rel.split("/")
        if not rel or rel.startswith("/") or _DRIVE.match(rel) or ".." in parts or "\x00" in rel:
            raise KenError(f"'{raw}' is outside the project. Use a path relative to the project root.")
        if rel not in self.index.files() or not self._guard.path_allowed(rel):
            raise KenError(f"'{rel}' is not an indexed file. Use paths shown in sources.")
        return rel

    def _view(self, rel: str) -> FileView:
        if rel not in self._files:
            self._files[rel] = FileView.load(self.index, rel)
        return self._files[rel]

    def _cap(self, text: str) -> str:
        if count_tokens(text) <= self.max_output_tokens:
            return text
        lines = text.split("\n")
        while lines and count_tokens("\n".join(lines) + "\n… (output truncated)") > self.max_output_tokens:
            lines = lines[: max(1, len(lines) * 3 // 4)] if len(lines) > 1 else []
        return "\n".join(lines) + "\n… (output truncated)"


def _text(args: Mapping[str, Any], key: str) -> str:
    value = args.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"'{key}' must be a non-empty string")
    if len(value) > MAX_ARG_CHARS:
        raise ValueError(f"'{key}' is longer than {MAX_ARG_CHARS} characters")
    return value.strip()


def _int(args: Mapping[str, Any], key: str, default: int) -> int:
    value = args.get(key, default)
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        value = int(value)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"'{key}' must be an integer")
    return value


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
