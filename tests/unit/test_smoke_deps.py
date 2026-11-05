"""Guards against API drift in pinned native deps (tree-sitter 0.26, lancedb 0.41)."""

from __future__ import annotations

import importlib
from pathlib import Path

import pyarrow as pa
import pytest
import tree_sitter as ts

# module, language function, snippet, node type expected among root children
GRAMMARS = [
    ("tree_sitter_python", "language", b"def f():\n    return 1\n", "function_definition"),
    ("tree_sitter_javascript", "language", b"function f() { return 1 }", "function_declaration"),
    ("tree_sitter_typescript", "language_typescript", b"function f(): number { return 1 }",
     "function_declaration"),
    ("tree_sitter_typescript", "language_tsx", b"function F() { return <div/> }", "function_declaration"),
    ("tree_sitter_go", "language", b"package m\nfunc F() int { return 1 }\n", "function_declaration"),
    ("tree_sitter_rust", "language", b"fn f() -> i32 { 1 }", "function_item"),
    ("tree_sitter_java", "language", b"class A { int f() { return 1; } }", "class_declaration"),
    ("tree_sitter_c", "language", b"int f(void) { return 1; }", "function_definition"),
    ("tree_sitter_cpp", "language", b"int f() { return 1; }", "function_definition"),
    ("tree_sitter_ruby", "language", b"def f\n  1\nend\n", "method"),
    ("tree_sitter_php", "language_php", b"<?php function f() { return 1; }", "function_definition"),
]


@pytest.mark.parametrize(("module", "func", "source", "node_type"), GRAMMARS)
def test_bundled_grammar_parses(module: str, func: str, source: bytes, node_type: str) -> None:
    language = ts.Language(getattr(importlib.import_module(module), func)())
    tree = ts.Parser(language).parse(source)
    types = {child.type for child in tree.root_node.children}
    assert node_type in types, types


def test_tree_sitter_query_cursor_api() -> None:
    import tree_sitter_python

    language = ts.Language(tree_sitter_python.language())
    tree = ts.Parser(language).parse(b"def foo():\n    pass\n\nclass Bar:\n    pass\n")
    query = ts.Query(
        language,
        "(function_definition name: (identifier) @fn) (class_definition name: (identifier) @cls)",
    )
    captures = ts.QueryCursor(query).captures(tree.root_node)
    assert [n.text for n in captures["fn"]] == [b"foo"]
    assert [n.text for n in captures["cls"]] == [b"Bar"]


def test_lancedb_fts_nullable_vector_merge_insert(tmp_path: Path) -> None:
    import lancedb
    from lancedb.index import FTS

    db = lancedb.connect(tmp_path / "db")
    schema = pa.schema(
        [
            pa.field("chunk_id", pa.string()),
            pa.field("search_text", pa.string()),
            pa.field("vector", pa.list_(pa.float32(), 4), nullable=True),
        ]
    )
    table = db.create_table("chunks", schema=schema)
    table.add([{"chunk_id": "a", "search_text": "get user token getusertoken", "vector": None}])
    table.create_index("search_text", config=FTS(), replace=True)
    table.add([{"chunk_id": "b", "search_text": "token refresh", "vector": None}])

    fts_ids = {r["chunk_id"] for r in table.search("token", query_type="fts").limit(10).to_list()}
    assert fts_ids == {"a", "b"}  # rows added after index build are still found

    table.merge_insert("chunk_id").when_matched_update_all().execute(
        [{"chunk_id": "a", "search_text": "get user token getusertoken", "vector": [1.0, 0.0, 0.0, 0.0]}]
    )
    hits = table.search([1.0, 0.0, 0.0, 0.0]).where("vector IS NOT NULL", prefilter=True).limit(10).to_list()
    assert [h["chunk_id"] for h in hits] == ["a"]
    assert table.count_rows() == 2


def test_child_nodes_outlive_temporary_parent() -> None:
    """tree-sitter 0.26.0 frees child nodes with their temporary parent (access violation on Windows).

    Guards the `tree-sitter==0.25.2` pin: run in a subprocess so a native crash fails the test, not pytest.
    """
    import subprocess
    import sys

    code = (
        "import gc, tree_sitter as ts, tree_sitter_python as tp\n"
        "src = b''.join(b'def f%d():\\n    return %d\\n\\n' % (i, i) for i in range(60))\n"
        "for _ in range(30):\n"
        "    t = ts.Parser(ts.Language(tp.language())).parse(src)\n"
        "    kids = t.root_node.named_children\n"
        "    gc.collect()\n"
        "    assert all(k.child_by_field_name('body').start_point.row >= 0 for k in kids)\n"
        "print('ok')\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0 and "ok" in result.stdout, result.stderr[-500:]
