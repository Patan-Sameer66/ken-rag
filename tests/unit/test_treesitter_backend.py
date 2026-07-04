"""Tests for the tree-sitter backend (Task 2.3) — TDD RED phase.

Run with:
    source .venv/Scripts/activate
    python -m pytest tests/unit/test_treesitter_backend.py -q
"""
from __future__ import annotations

from pathlib import Path

FIXTURES_DIR = Path(__file__).parent.parent / "fakes" / "fixtures_repo"
JS_FIXTURE = FIXTURES_DIR / "sample.js"
GO_FIXTURE = FIXTURES_DIR / "sample.go"


def _spans_by_name(spans, name):
    return next(s for s in spans if s.name == name)


class TestParseJavaScript:
    def test_returns_span_for_top_level_function(self) -> None:
        from ken_rag.chunking.code.treesitter_backend import parse

        source = JS_FIXTURE.read_text(encoding="utf-8")
        spans = parse(source, "javascript")

        span = _spans_by_name(spans, "parseConfig")
        assert span.kind == "function"
        assert span.line_start == 5
        assert span.line_end == 7
        assert span.header_text == "function parseConfig(raw)"

    def test_returns_span_for_class(self) -> None:
        from ken_rag.chunking.code.treesitter_backend import parse

        source = JS_FIXTURE.read_text(encoding="utf-8")
        spans = parse(source, "javascript")

        span = _spans_by_name(spans, "ConfigLoader")
        assert span.kind == "class"
        assert span.line_start == 9
        assert span.line_end == 21
        assert span.header_text == "class ConfigLoader"

    def test_returns_spans_for_each_method(self) -> None:
        from ken_rag.chunking.code.treesitter_backend import parse

        source = JS_FIXTURE.read_text(encoding="utf-8")
        spans = parse(source, "javascript")

        ctor_span = _spans_by_name(spans, "constructor")
        assert ctor_span.kind == "method"
        assert ctor_span.line_start == 10
        assert ctor_span.line_end == 12
        assert ctor_span.header_text == "constructor(path = DEFAULT_CONFIG_PATH)"

        load_span = _spans_by_name(spans, "load")
        assert load_span.kind == "method"
        assert load_span.line_start == 14
        assert load_span.line_end == 16
        assert load_span.header_text == "load()"

        save_span = _spans_by_name(spans, "save")
        assert save_span.kind == "method"
        assert save_span.line_start == 18
        assert save_span.line_end == 20
        assert save_span.header_text == "save(data)"

    def test_does_not_treat_methods_as_top_level_functions(self) -> None:
        from ken_rag.chunking.code.treesitter_backend import parse

        source = JS_FIXTURE.read_text(encoding="utf-8")
        spans = parse(source, "javascript")

        function_names = [s.name for s in spans if s.kind == "function"]
        assert function_names == ["parseConfig"]

    def test_all_spans_are_symbol_span_instances(self) -> None:
        from ken_rag.chunking.code.language_map import SymbolSpan
        from ken_rag.chunking.code.treesitter_backend import parse

        source = JS_FIXTURE.read_text(encoding="utf-8")
        spans = parse(source, "javascript")

        assert spans
        assert all(isinstance(s, SymbolSpan) for s in spans)


class TestParseGo:
    def test_returns_span_for_top_level_function(self) -> None:
        from ken_rag.chunking.code.treesitter_backend import parse

        source = GO_FIXTURE.read_text(encoding="utf-8")
        spans = parse(source, "go")

        span = _spans_by_name(spans, "ParseConfig")
        assert span.kind == "function"
        assert span.line_start == 10
        assert span.line_end == 16
        assert span.header_text == "func ParseConfig(raw string) (*Config, error)"

    def test_returns_span_for_method_with_receiver(self) -> None:
        from ken_rag.chunking.code.treesitter_backend import parse

        source = GO_FIXTURE.read_text(encoding="utf-8")
        spans = parse(source, "go")

        span = _spans_by_name(spans, "Load")
        assert span.kind == "method"
        assert span.line_start == 24
        assert span.line_end == 26
        assert span.header_text == "func (c *Config) Load() (*Config, error)"

    def test_returns_span_for_struct_type_as_class(self) -> None:
        from ken_rag.chunking.code.treesitter_backend import parse

        source = GO_FIXTURE.read_text(encoding="utf-8")
        spans = parse(source, "go")

        span = _spans_by_name(spans, "Config")
        assert span.kind == "class"
        assert span.line_start == 19
        assert span.line_end == 21

    def test_all_spans_are_symbol_span_instances(self) -> None:
        from ken_rag.chunking.code.language_map import SymbolSpan
        from ken_rag.chunking.code.treesitter_backend import parse

        source = GO_FIXTURE.read_text(encoding="utf-8")
        spans = parse(source, "go")

        assert spans
        assert all(isinstance(s, SymbolSpan) for s in spans)


class TestUnknownGrammar:
    def test_returns_none_for_unsupported_grammar(self) -> None:
        from ken_rag.chunking.code.treesitter_backend import parse

        result = parse("function f() {}", "not_a_real_language")
        assert result is None
