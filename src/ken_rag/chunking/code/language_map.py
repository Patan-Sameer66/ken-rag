"""Language map + symbol-span model for code-aware chunking (Task 2.1).

backend_for(ext)  — map a file extension to the (backend, grammar) pair used
                    to select a code parser: "ast" (stdlib ast, Python only)
                    or "treesitter" (tree-sitter-language-pack grammars).
SymbolSpan        — a single parsed symbol (function/class/method/module)
                    with its line range and header text, produced by code
                    parsers before chunking.

Design notes
------------
* The extension set here mirrors ken_rag.parsing.registry._EXT_TO_FILE_TYPE
  (lines 34-44) — every extension routed to FileType.CODE must have an entry.
* `.h` defaults to the C grammar. C++ headers also use `.h`, but the
  extension alone can't disambiguate; C is the more conservative default.
* No I/O or business logic here; this module is pure.
"""
from __future__ import annotations

from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Extension → (backend, grammar) mapping
# ---------------------------------------------------------------------------

EXT_TO_GRAMMAR: dict[str, tuple[str, str | None]] = {
    ".py": ("ast", None),
    ".js": ("treesitter", "javascript"),
    ".ts": ("treesitter", "typescript"),
    ".go": ("treesitter", "go"),
    ".rs": ("treesitter", "rust"),
    ".java": ("treesitter", "java"),
    ".c": ("treesitter", "c"),
    ".cpp": ("treesitter", "cpp"),
    # C++ headers also use .h, but the extension alone can't disambiguate
    # from C headers — default to the C grammar.
    ".h": ("treesitter", "c"),
    ".rb": ("treesitter", "ruby"),
    ".php": ("treesitter", "php"),
}


def backend_for(ext: str) -> tuple[str, str | None] | None:
    """Return the (backend, grammar) pair for *ext*, or None if unknown.

    *ext* is a file extension with leading dot, e.g. ".py". For the "ast"
    backend, grammar is always None since Python uses the stdlib `ast`
    module rather than a tree-sitter grammar.
    """
    return EXT_TO_GRAMMAR.get(ext)


# ---------------------------------------------------------------------------
# SymbolSpan
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SymbolSpan:
    """A single symbol (function/class/method/module) found by a code parser.

    `kind` holds a ken_rag.domain.enums.ChunkKind string value (e.g.
    "function", "class", "method", "module"), stored as `str` to match how
    Chunk.chunk_kind is stored in ken_rag.domain.models.
    """

    name: str
    kind: str
    line_start: int
    line_end: int
    header_text: str
