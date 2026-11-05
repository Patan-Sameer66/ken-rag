"""Python `ast` fallback for files tree-sitter parses with errors (e.g. newer syntax than the grammar)."""

from __future__ import annotations

import ast
from collections.abc import Iterable

from ken.chunk.treesitter import MAX_DOC_LINES, MAX_SIGNATURE_CHARS, MAX_SIGNATURE_LINES, leading_comment_row
from ken.chunk.types import Definition

_FUNCS = (ast.FunctionDef, ast.AsyncFunctionDef)
_BLOCKS = (ast.If, ast.Try, ast.With, ast.AsyncWith, ast.For, ast.AsyncFor, ast.While)


def extract_python_definitions(text: str) -> tuple[Definition, ...] | None:
    """Definitions via the stdlib parser, or None on a syntax error."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    return tuple(_collect(tree.body, text.split("\n")))


def _collect(statements: Iterable[ast.stmt], lines: list[str]) -> list[Definition]:
    found: list[Definition] = []
    for stmt in statements:
        if isinstance(stmt, (*_FUNCS, ast.ClassDef)):
            found.append(_definition(stmt, lines))
        elif isinstance(stmt, _BLOCKS):
            for body in _bodies(stmt):
                found.extend(_collect(body, lines))
    return found


def _definition(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef, lines: list[str]) -> Definition:
    first = min([node.lineno, *(d.lineno for d in node.decorator_list)]) - 1
    start = leading_comment_row(lines, first, ("#",), ("#!",))
    is_class = isinstance(node, ast.ClassDef)
    return Definition(
        name=node.name,
        kind="class" if is_class else "function",
        start_row=start,
        end_row=(node.end_lineno or node.lineno) - 1,
        signature=_signature(node, lines),
        doc=_docstring(node, lines),
        children=tuple(_collect(node.body, lines)) if is_class else (),
    )


def _signature(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef, lines: list[str]) -> str:
    first = node.lineno - 1
    body_row = node.body[0].lineno - 1 if node.body else first
    last = body_row - 1 if body_row > first else first
    rows = lines[first : last + 1][:MAX_SIGNATURE_LINES]
    return "\n".join(rows).rstrip()[:MAX_SIGNATURE_CHARS]


def _docstring(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef, lines: list[str]) -> str:
    if ast.get_docstring(node, clean=False) is None:
        return ""
    first = node.body[0]
    rows = lines[first.lineno - 1 : (first.end_lineno or first.lineno)]
    return "\n".join(rows[:MAX_DOC_LINES]).rstrip()


def _bodies(stmt: ast.stmt) -> list[list[ast.stmt]]:
    bodies = [getattr(stmt, name, None) for name in ("body", "orelse", "finalbody")]
    handlers = [h.body for h in getattr(stmt, "handlers", [])]
    return [b for b in [*bodies, *handlers] if b]
