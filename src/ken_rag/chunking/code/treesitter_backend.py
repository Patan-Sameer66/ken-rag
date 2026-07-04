"""Tree-sitter backend (language-pack) for code-aware chunking (Task 2.3).

parse(source, grammar) — parse *source* text with the tree-sitter grammar
                          named *grammar* (via `tree_sitter_language_pack`)
                          and return a flat list of `SymbolSpan`s: one per
                          top-level function, top-level class/struct-like
                          type, and method (a function nested one level
                          inside a class/struct body, or declared with a
                          receiver as in Go).

Returns `None` (rather than raising) when *grammar* is not a name
`tree_sitter_language_pack` can supply a parser for — this is a typed
"I can't handle this" signal; the caller (a later task, `code_chunker.py`)
is expected to fall back to a different chunker in that case.

Design notes
------------
* API note (verified experimentally against the installed versions —
  tree_sitter==0.25.2, tree_sitter_language_pack==1.10.8): this build's
  `Parser.parse()` takes a `str` directly (NOT `bytes`, unlike the classic
  tree-sitter Python binding). `Tree.root_node` and `Node.children` are
  *methods* here, not properties — the real API surface is
  `tree.root_node()`, `node.kind()`, `node.child(i)`, `node.child_count()`,
  `node.child_by_field_name(name)`, `node.start_position()` /
  `node.end_position()` (each a `Point` with `.row`/`.column`, 0-indexed),
  and `node.start_byte()` / `node.end_byte()`. There is no `.type` or
  `.start_point`/`.text` attribute on nodes in this build — use `.kind()`,
  `.start_position()`, and byte-offset slicing of the original source
  string instead. Confirmed via `tree.root_node().to_sexp()` and manual
  tree walks (see task notes) rather than assumed from memory.
* `tree_sitter_language_pack.get_parser(name)` raises a plain `RuntimeError`
  for an unsupported/unknown grammar name (verified experimentally:
  `get_parser("not_a_real_language")` raises
  `RuntimeError: Download error: Language '...' not available for
  download.`). We catch `LookupError | RuntimeError` broadly (LookupError
  as a defensive superset in case a future version raises a more specific
  subclass) and return `None`.
* Per-grammar "which node kind means function/class/method" table is kept
  here (not in `language_map.py`) since it is backend-specific mechanics
  rather than a pure extension/grammar-name mapping — `language_map.py`
  stays a small, backend-agnostic data module.
* `header_text` rule: the source text from the symbol node's start byte up
  to (not including) its `body` field's start byte, stripped of leading and
  trailing whitespace. For Go's `type_declaration` (no `body` field), we
  fall back to the node's first source line, stripped. This mirrors
  `python_ast_backend.py`'s "signature line" concept but derived from the
  actual body boundary rather than a fixed line, since tree-sitter grammars
  don't reliably put the whole signature on `node.lineno`'s line the way
  Python's `ast` does (e.g. multi-line parameter lists).
* Line ranges use `start_position().row + 1` / `end_position().row + 1` to
  convert tree-sitter's 0-indexed rows to 1-indexed `line_start`/`line_end`,
  matching `python_ast_backend.py`'s convention.
* No I/O — `parse` takes source text, not a file path.
"""
from __future__ import annotations

from typing import NamedTuple

from ken_rag.chunking.code.language_map import SymbolSpan
from ken_rag.domain.enums import ChunkKind

try:
    from tree_sitter_language_pack import get_parser
except ImportError:  # pragma: no cover - dependency is required, defensive only
    get_parser = None  # type: ignore[assignment]


class _NodeKinds(NamedTuple):
    """Which tree-sitter node kinds count as function/class/method for a grammar."""

    function: frozenset[str]
    class_: frozenset[str]
    method: frozenset[str]


# Per-grammar node-kind tables. Confirmed experimentally via
# `tree.root_node().to_sexp()` against `tree_sitter_language_pack` 1.10.8 —
# see module docstring. Only JS and Go are populated for Task 2.3; other
# grammars in `language_map.EXT_TO_GRAMMAR` can be added here later without
# touching the parsing logic below.
_NODE_KINDS: dict[str, _NodeKinds] = {
    "javascript": _NodeKinds(
        function=frozenset({"function_declaration"}),
        class_=frozenset({"class_declaration"}),
        method=frozenset({"method_definition"}),
    ),
    "go": _NodeKinds(
        function=frozenset({"function_declaration"}),
        class_=frozenset({"type_declaration"}),
        method=frozenset({"method_declaration"}),
    ),
}


def parse(source: str, grammar: str) -> list[SymbolSpan] | None:
    """Parse *source* text using the named tree-sitter *grammar*.

    Returns one span per top-level function, top-level class-like type, and
    method, using the per-grammar node-kind table in `_NODE_KINDS`.

    Returns `None` if *grammar* is not supported by
    `tree_sitter_language_pack` (unknown grammar name), or if this module
    has no node-kind table for *grammar* yet — both are treated as the same
    "I can't handle this" signal. Callers should fall back to a different
    chunker in that case rather than treating `None` as an error.
    """
    if get_parser is None:  # pragma: no cover - defensive, see import guard
        return None

    kinds = _NODE_KINDS.get(grammar)
    if kinds is None:
        return None

    try:
        parser = get_parser(grammar)
    except (LookupError, RuntimeError):
        return None

    tree = parser.parse(source)
    root = tree.root_node()

    spans: list[SymbolSpan] = []
    for i in range(root.child_count()):
        node = root.child(i)
        node_kind = node.kind()

        if node_kind in kinds.function:
            spans.append(_build_span(node, source, ChunkKind.FUNCTION))
        elif node_kind in kinds.class_:
            spans.append(_build_span(node, source, ChunkKind.CLASS))
            spans.extend(_method_spans(node, source, kinds))
        elif node_kind in kinds.method:
            # Grammars like Go declare methods (with a receiver) at the top
            # level rather than nested inside a class/struct body.
            spans.append(_build_span(node, source, ChunkKind.METHOD))

    return spans


def _method_spans(class_node, source: str, kinds: _NodeKinds) -> list[SymbolSpan]:
    """Return method spans found directly inside *class_node*'s body, if any."""
    body = class_node.child_by_field_name("body")
    if body is None:
        return []

    methods: list[SymbolSpan] = []
    for i in range(body.child_count()):
        member = body.child(i)
        if member.kind() in kinds.method:
            methods.append(_build_span(member, source, ChunkKind.METHOD))
    return methods


def _build_span(node, source: str, kind: ChunkKind) -> SymbolSpan:
    """Build a `SymbolSpan` for a function/class/method tree-sitter node."""
    start_point = node.start_position()
    end_point = node.end_position()

    name = _node_name(node, source, kind)
    header_text = _header_text(node, source)

    return SymbolSpan(
        name=name,
        kind=kind.value,
        line_start=start_point.row + 1,
        line_end=end_point.row + 1,
        header_text=header_text,
    )


def _node_name(node, source: str, kind: ChunkKind) -> str:
    """Extract the symbol's name from its `name` field.

    Go's `type_declaration` has no `name` field directly — the name lives on
    its child `type_spec` node instead, so we look one level deeper for
    class-kind spans that don't expose `name` themselves.
    """
    name_node = node.child_by_field_name("name")
    if name_node is None and kind is ChunkKind.CLASS:
        for i in range(node.child_count()):
            child = node.child(i)
            name_node = child.child_by_field_name("name")
            if name_node is not None:
                break
    if name_node is None:
        return "<anonymous>"
    return source[name_node.start_byte() : name_node.end_byte()]


def _header_text(node, source: str) -> str:
    """Extract a signature-line header for *node*.

    Rule: the source text from `node`'s start byte up to (not including) its
    `body` field's start byte, stripped. Nodes without a `body` field (e.g.
    Go's `type_declaration`) fall back to the node's first source line,
    stripped.
    """
    body = node.child_by_field_name("body")
    if body is not None:
        return source[node.start_byte() : body.start_byte()].strip()

    full_text = source[node.start_byte() : node.end_byte()]
    return full_text.splitlines()[0].strip()
