"""Python AST backend for code-aware chunking (Task 2.2).

parse(source) — parse Python source text with the stdlib `ast` module and
                 return a flat list of `SymbolSpan`s: one per top-level
                 function, top-level class, and method (a function/async
                 function defined directly inside a class body), plus a
                 single `module` span covering any leftover top-level lines
                 (imports, module docstring, constants, etc.) that are not
                 part of a function or class.

Design notes
------------
* Only top-level defs are considered "functions"/"classes" and only defs one
  level inside a class body are considered "methods" — nested/inner
  functions are not treated as separate spans (they're absorbed into their
  enclosing function's span).
* `header_text` is the def/class signature line as it appears in the source
  (reconstructed via `ast.unparse`'s equivalent — here we just slice the
  source line at `node.lineno`), plus the first line of the docstring (if
  any) on a second line, indented with 4 spaces and wrapped in triple quotes.
  Format:
      "<signature line>"                              (no docstring)
      "<signature line>\n    \"\"\"<docstring first line>\"\"\""  (with docstring)
* Syntax errors are NOT caught here — `ast.parse` raises `SyntaxError`
  naturally and it propagates to the caller. A later task (`code_chunker.py`)
  is responsible for catching it and falling back to a generic chunker.
* No I/O — `parse` takes source text, not a file path.
"""
from __future__ import annotations

import ast

from ken_rag.chunking.code.language_map import SymbolSpan
from ken_rag.domain.enums import ChunkKind

_DefNode = ast.FunctionDef | ast.AsyncFunctionDef


def parse(source: str) -> list[SymbolSpan]:
    """Parse *source* (Python code text) into a list of `SymbolSpan`s.

    Returns one span per top-level function, top-level class, and method,
    plus a single `module`-kind span covering any top-level lines not
    claimed by a function or class (imports, constants, module docstring).

    Raises `SyntaxError` if *source* is not valid Python — this is
    intentional; callers are responsible for catching it and falling back.
    """
    tree = ast.parse(source)
    lines = source.splitlines()
    total_lines = len(lines)

    spans: list[SymbolSpan] = []
    covered_top_level_lines: set[int] = set()

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            spans.append(_build_span(node, lines, ChunkKind.CLASS))
            covered_top_level_lines.update(range(node.lineno, node.end_lineno + 1))
            for member in node.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    spans.append(_build_span(member, lines, ChunkKind.METHOD))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            spans.append(_build_span(node, lines, ChunkKind.FUNCTION))
            covered_top_level_lines.update(range(node.lineno, node.end_lineno + 1))

    leftover_lines = sorted(set(range(1, total_lines + 1)) - covered_top_level_lines)
    if leftover_lines:
        spans.append(
            SymbolSpan(
                name="<module>",
                kind=ChunkKind.MODULE.value,
                line_start=leftover_lines[0],
                line_end=leftover_lines[-1],
                header_text="",
            )
        )

    return spans


def _build_span(node: _DefNode | ast.ClassDef, lines: list[str], kind: ChunkKind) -> SymbolSpan:
    """Build a `SymbolSpan` for a function/async-function/class node."""
    assert node.end_lineno is not None  # Python 3.8+ always sets this for parsed trees
    signature_line = lines[node.lineno - 1].strip()
    header_text = signature_line

    docstring = ast.get_docstring(node, clean=True)
    if docstring:
        first_line = docstring.splitlines()[0]
        header_text = f'{signature_line}\n    """{first_line}"""'

    return SymbolSpan(
        name=node.name,
        kind=kind.value,
        line_start=node.lineno,
        line_end=node.end_lineno,
        header_text=header_text,
    )
