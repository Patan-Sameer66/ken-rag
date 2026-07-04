"""Tests for language map + symbol-span model (Task 2.1) — TDD RED phase.

Run with:
    source .venv/Scripts/activate
    python -m pytest tests/unit/test_language_map.py -q
"""
from __future__ import annotations

import dataclasses

import pytest


# ---------------------------------------------------------------------------
# backend_for()
# ---------------------------------------------------------------------------


class TestBackendFor:
    def test_python_maps_to_ast_backend(self) -> None:
        from ken_rag.chunking.code.language_map import backend_for

        assert backend_for(".py") == ("ast", None)

    def test_javascript_maps_to_treesitter(self) -> None:
        from ken_rag.chunking.code.language_map import backend_for

        assert backend_for(".js") == ("treesitter", "javascript")

    def test_typescript_maps_to_treesitter(self) -> None:
        from ken_rag.chunking.code.language_map import backend_for

        assert backend_for(".ts") == ("treesitter", "typescript")

    def test_go_maps_to_treesitter(self) -> None:
        from ken_rag.chunking.code.language_map import backend_for

        assert backend_for(".go") == ("treesitter", "go")

    def test_rust_maps_to_treesitter(self) -> None:
        from ken_rag.chunking.code.language_map import backend_for

        assert backend_for(".rs") == ("treesitter", "rust")

    def test_java_maps_to_treesitter(self) -> None:
        from ken_rag.chunking.code.language_map import backend_for

        assert backend_for(".java") == ("treesitter", "java")

    def test_c_maps_to_treesitter(self) -> None:
        from ken_rag.chunking.code.language_map import backend_for

        assert backend_for(".c") == ("treesitter", "c")

    def test_cpp_maps_to_treesitter(self) -> None:
        from ken_rag.chunking.code.language_map import backend_for

        assert backend_for(".cpp") == ("treesitter", "cpp")

    def test_header_maps_to_c_grammar(self) -> None:
        """`.h` defaults to the C grammar (a reasonable default; C++ headers
        also use `.h` but there is no reliable way to distinguish them from
        the extension alone)."""
        from ken_rag.chunking.code.language_map import backend_for

        assert backend_for(".h") == ("treesitter", "c")

    def test_ruby_maps_to_treesitter(self) -> None:
        from ken_rag.chunking.code.language_map import backend_for

        assert backend_for(".rb") == ("treesitter", "ruby")

    def test_php_maps_to_treesitter(self) -> None:
        from ken_rag.chunking.code.language_map import backend_for

        assert backend_for(".php") == ("treesitter", "php")

    def test_unknown_extension_returns_none(self) -> None:
        from ken_rag.chunking.code.language_map import backend_for

        assert backend_for(".xyz") is None


# ---------------------------------------------------------------------------
# SymbolSpan
# ---------------------------------------------------------------------------


class TestSymbolSpan:
    def test_constructs_with_expected_fields(self) -> None:
        from ken_rag.chunking.code.language_map import SymbolSpan

        span = SymbolSpan(
            name="foo",
            kind="function",
            line_start=1,
            line_end=5,
            header_text="def foo():",
        )
        assert span.name == "foo"
        assert span.kind == "function"
        assert span.line_start == 1
        assert span.line_end == 5
        assert span.header_text == "def foo():"

    def test_is_frozen(self) -> None:
        from ken_rag.chunking.code.language_map import SymbolSpan

        span = SymbolSpan(
            name="foo",
            kind="function",
            line_start=1,
            line_end=5,
            header_text="def foo():",
        )
        with pytest.raises(dataclasses.FrozenInstanceError):
            span.name = "bar"  # type: ignore[misc]
