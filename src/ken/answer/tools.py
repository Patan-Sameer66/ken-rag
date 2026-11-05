"""Read-only tools for the agentic `ken ask` loop: search, find_symbol, read_lines, grep.

Everything is served from the INDEX (already filtered for ignore rules and secrets) and re-checked with
the serve-time guard and the secret scanner — no tool reads arbitrary files from disk, so
`../../etc/passwd`, ignored files and unindexed files are unreachable by construction. Tools never
raise: failures come back as text the model can act on. Each result is capped first and then registered
as a numbered source, so a source's body is exactly what the model saw.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from ken.answer.citations import Source
from ken.answer.context import FileView, count_tokens
from ken.config import Settings
from ken.errors import KenError
from ken.ingest.secrets import scan_secrets
from ken.log import get_logger
from ken.mcp.guard import ServeGuard
from ken.models.embedder import Embedder
from ken.models.llm import ToolCall, ToolSpec
from ken.search.hybrid import search
from ken.search.symbols import find_symbol
from ken.search.types import SearchResult
from ken.store.db import Index, sql_string
from ken.store.meta import FileEntry

MAX_READ_LINES = 200
MAX_GREP_MATCHES = 40
GREP_ROW_SCAN = 2000  # chunk rows scanned per grep (path prefix is filtered in SQL first)
MAX_ARG_CHARS = 300
MIN_OUTPUT_TOKENS = 120
MIN_PART_TOKENS = 60
TOOL_K = 5
TRUNCATED = "\n… (truncated)"
_DRIVE = re.compile(r"^[A-Za-z]:")
_log = get_logger("answer.tools")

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

@dataclass(frozen=True)
class _Part:
    location: str
    symbol: str | None
    body: str


class ToolBox:
    def __init__(self, index: Index, embedder: Embedder | None, settings: Settings, max_output_tokens: int) -> None:
        self.index, self.embedder, self.settings = index, embedder, settings
        self.max_output_tokens = max(MIN_OUTPUT_TOKENS, max_output_tokens)
        self.sources: list[Source] = []
        self._guard = ServeGuard.for_root(index.root, settings)
        self._files: dict[str, FileView] = {}
        self._entries: dict[str, FileEntry] | None = None
        self._handlers: dict[str, Callable[[Mapping[str, Any]], list[_Part] | str]] = {
            "search": self._search,
            "find_symbol": self._find_symbol,
            "read_lines": self._read_lines,
            "grep": self._grep,
        }

    def call(self, call: ToolCall, max_tokens: int | None = None) -> str:
        """Run one tool; never raises. Output fits `max_tokens` (default: `max_output_tokens`)."""
        handler = self._handlers.get(call.name)
        if handler is None:
            return f"error: unknown tool '{call.name}'. Available: {', '.join(self._handlers)}."
        if "_raw" in call.arguments:
            return f"error: arguments for {call.name} were not a JSON object; send named arguments."
        try:
            outcome = handler(call.arguments)
        except KenError as exc:
            return f"error: {exc.message}"
        except (ValueError, TypeError) as exc:
            return f"error: bad arguments for {call.name}: {exc}"
        except Exception:  # a tool must never abort the answer (LanceDB / IO errors)
            _log.warning("tool %s failed", call.name, exc_info=True)
            return f"error: {call.name} failed; try another tool or different arguments."
        if isinstance(outcome, str):
            return outcome
        return self._render(outcome, max_tokens or self.max_output_tokens)

    # -- tools ----------------------------------------------------------------------------------

    def _search(self, args: Mapping[str, Any]) -> list[_Part] | str:
        query = _text(args, "query")
        response = search(self.index, self.embedder, query, k=TOOL_K, config=self.settings.search)
        return self._results(response.results, f"No results for {query!r}.")

    def _find_symbol(self, args: Mapping[str, Any]) -> list[_Part] | str:
        name = _text(args, "name")
        return self._results(find_symbol(self.index, name, limit=TOOL_K), f"No definition named {name!r}.")

    def _read_lines(self, args: Mapping[str, Any]) -> list[_Part] | str:
        rel = self._checked_path(_text(args, "path"))
        if self._kind(rel) == "pdf":
            return f"error: {rel} is a PDF; use search to find and cite its pages."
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
        return [_Part(f"{rel}:{start}-{end}", None, body)]

    def _grep(self, args: Mapping[str, Any]) -> list[_Part] | str:
        needle = _text(args, "text").lower()
        if "\n" in needle:
            return "error: grep matches within one line; drop the newline."
        prefix = _prefix(args.get("path_prefix"))
        clauses = [f"lower(text) LIKE {sql_string('%' + _escape_like(needle) + '%')}"]
        if prefix:
            clauses.append(f"rel_path LIKE {sql_string(_escape_like(prefix) + '%')}")
        query = self.index.table.search().where(" AND ".join(clauses))
        rows = query.select(["rel_path", "text", "line_start", "line_end"]).limit(GREP_ROW_SCAN).to_list()
        hits = self._grep_hits(rows, needle)
        if not hits:
            return f"No indexed line contains {needle!r}."
        parts, count = [], 0
        for rel, lines in sorted(hits.items()):
            numbers = sorted(lines)[: MAX_GREP_MATCHES - count]
            count += len(numbers)
            span = f"{numbers[0]}-{numbers[-1]}"
            label = f"{rel} (text lines {span})" if self._kind(rel) == "pdf" else f"{rel}:{span}"
            parts.append(_Part(label, None, "\n".join(f"{n}: {lines[n]}" for n in numbers)))
            if count >= MAX_GREP_MATCHES:
                break
        return parts

    def _grep_hits(self, rows: list[dict[str, Any]], needle: str) -> dict[str, dict[int, str]]:
        hits: dict[str, dict[int, str]] = {}
        for row in rows:
            if not self._guard.path_allowed(row["rel_path"]):
                continue
            count = row["line_end"] - row["line_start"] + 1
            for offset, line in enumerate(row["text"].split("\n")[:count]):
                if needle in line.lower() and not scan_secrets(line):  # never echo credential lines
                    hits.setdefault(row["rel_path"], {})[row["line_start"] + offset] = line
        return hits

    # -- helpers --------------------------------------------------------------------------------

    def _results(self, results: tuple[SearchResult, ...] | list[SearchResult], empty: str) -> list[_Part] | str:
        kept, _ = self._guard.filter(list(results))
        return [_Part(r.location, r.symbol, r.snippet) for r in kept] or empty

    def _render(self, parts: list[_Part], max_tokens: int) -> str:
        """Cap each part to its share, register exactly what the model will see, render."""
        share = max(MIN_PART_TOKENS, max_tokens // max(1, len(parts)))
        rendered: list[str] = []
        used = 0
        for part in parts:
            if used + MIN_PART_TOKENS > max_tokens:
                rendered.append(f"… {len(parts) - len(rendered)} more result(s) omitted (output limit)")
                break
            text = self._register(part.location, part.symbol, _fit_lines(part.body, min(share, max_tokens - used)))
            used += count_tokens(text)
            rendered.append(text)
        return "\n\n".join(rendered)

    def _register(self, location: str, symbol: str | None, body: str) -> str:
        existing = next(
            (s for s in self.sources if s.location == location and s.symbol == symbol and s.body == body), None
        )
        source = existing or Source(number=len(self.sources) + 1, location=location, symbol=symbol, body=body)
        if existing is None:
            self.sources.append(source)
        fence = "````" if "```" in body else "```"
        head = f"[{source.number}] {location}" + (f" · {symbol}" if symbol else "")
        return f"{head}\n{fence}\n{body}\n{fence}"

    def _checked_path(self, raw: str) -> str:
        rel = _relative(raw)
        if not rel or rel.startswith("/") or _DRIVE.match(rel) or ".." in rel.split("/") or "\x00" in rel:
            raise KenError(f"'{raw}' is outside the project. Use a path relative to the project root.")
        if rel not in self._index_entries() or not self._guard.path_allowed(rel):
            raise KenError(f"'{rel}' is not an indexed file. Use paths shown in sources.")
        return rel

    def _index_entries(self) -> dict[str, FileEntry]:
        if self._entries is None:
            self._entries = self.index.files()
        return self._entries

    def _kind(self, rel: str) -> str:
        entry = self._index_entries().get(rel)
        return entry.kind if entry else ""

    def _view(self, rel: str) -> FileView:
        if rel not in self._files:
            self._files[rel] = FileView.load(self.index, rel)
        return self._files[rel]


def _fit_lines(body: str, max_tokens: int) -> str:
    if count_tokens(body) <= max_tokens:
        return body
    lines = body.split("\n")
    while len(lines) > 1 and count_tokens("\n".join(lines) + TRUNCATED) > max_tokens:
        lines = lines[: len(lines) * 3 // 4]
    kept = "\n".join(lines)
    while kept and count_tokens(kept + TRUNCATED) > max_tokens:  # one huge line: cut characters
        kept = kept[: len(kept) * 3 // 4]
    return kept + TRUNCATED


def _relative(raw: str) -> str:
    rel = raw.replace("\\", "/").strip()
    while rel.startswith("./"):
        rel = rel[2:]
    return rel


def _prefix(raw: object) -> str:
    if raw is None:
        return ""
    if not isinstance(raw, str) or len(raw) > MAX_ARG_CHARS:
        raise ValueError("'path_prefix' must be a short string")
    return _relative(raw).lstrip("/")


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
