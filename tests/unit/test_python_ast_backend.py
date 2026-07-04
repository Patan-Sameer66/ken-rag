"""Tests for the Python AST backend (Task 2.2) — TDD RED phase.

Run with:
    source .venv/Scripts/activate
    python -m pytest tests/unit/test_python_ast_backend.py -q
"""
from __future__ import annotations

from pathlib import Path

import pytest

FIXTURE_PATH = Path(__file__).parent.parent / "fakes" / "fixtures_repo" / "sample.py"


def _spans_by_name(spans, name):
    return next(s for s in spans if s.name == name)


class TestParse:
    def test_returns_span_for_top_level_function(self) -> None:
        from ken_rag.chunking.code.python_ast_backend import parse

        source = FIXTURE_PATH.read_text(encoding="utf-8")
        spans = parse(source)

        span = _spans_by_name(spans, "parse_config")
        assert span.kind == "function"
        assert span.line_start == 9
        assert span.line_end == 11
        assert span.header_text == (
            'def parse_config(raw: str) -> dict:\n    """Parse a JSON config string into a dict."""'
        )

    def test_returns_span_for_class(self) -> None:
        from ken_rag.chunking.code.python_ast_backend import parse

        source = FIXTURE_PATH.read_text(encoding="utf-8")
        spans = parse(source)

        span = _spans_by_name(spans, "ConfigLoader")
        assert span.kind == "class"
        assert span.line_start == 14
        assert span.line_end == 27
        assert span.header_text == (
            'class ConfigLoader:\n    """Loads and saves configuration from disk."""'
        )

    def test_returns_spans_for_each_method(self) -> None:
        from ken_rag.chunking.code.python_ast_backend import parse

        source = FIXTURE_PATH.read_text(encoding="utf-8")
        spans = parse(source)

        init_span = _spans_by_name(spans, "__init__")
        assert init_span.kind == "method"
        assert init_span.line_start == 17
        assert init_span.line_end == 18
        assert init_span.header_text == 'def __init__(self, path: str = DEFAULT_CONFIG_PATH) -> None:'

        load_span = _spans_by_name(spans, "load")
        assert load_span.kind == "method"
        assert load_span.line_start == 20
        assert load_span.line_end == 23
        assert load_span.header_text == (
            'def load(self) -> dict:\n    """Read the config file and parse it."""'
        )

        save_span = _spans_by_name(spans, "save")
        assert save_span.kind == "method"
        assert save_span.line_start == 25
        assert save_span.line_end == 27
        assert save_span.header_text == 'def save(self, data: dict) -> None:'

    def test_does_not_treat_methods_as_top_level_functions(self) -> None:
        from ken_rag.chunking.code.python_ast_backend import parse

        source = FIXTURE_PATH.read_text(encoding="utf-8")
        spans = parse(source)

        function_names = [s.name for s in spans if s.kind == "function"]
        assert function_names == ["parse_config"]

    def test_captures_leftover_module_level_code_as_single_module_span(self) -> None:
        """Leftover top-level lines (imports/constants + blank lines between
        defs) are captured as a single span spanning min..max leftover line,
        so no line is silently dropped. In this fixture the leftover lines
        are 1-8 (docstring/imports/constant) and 12-13 (blank lines between
        the function and class), so the span covers 1-13."""
        from ken_rag.chunking.code.python_ast_backend import parse

        source = FIXTURE_PATH.read_text(encoding="utf-8")
        spans = parse(source)

        module_spans = [s for s in spans if s.kind == "module"]
        assert len(module_spans) == 1
        span = module_spans[0]
        assert span.line_start == 1
        assert span.line_end == 13

    def test_no_orphan_lines_all_lines_covered(self) -> None:
        """Every source line must fall inside at least one returned span."""
        from ken_rag.chunking.code.python_ast_backend import parse

        source = FIXTURE_PATH.read_text(encoding="utf-8")
        spans = parse(source)

        total_lines = len(source.splitlines())
        covered = set()
        for span in spans:
            covered.update(range(span.line_start, span.line_end + 1))

        # Top-level spans (function/class/module) must jointly cover 1..total_lines.
        # (Method spans are nested inside the class span's range, so we only need
        # non-method spans to fully tile the file.)
        top_level = [s for s in spans if s.kind != "method"]
        top_covered: set[int] = set()
        for span in top_level:
            top_covered.update(range(span.line_start, span.line_end + 1))
        assert top_covered == set(range(1, total_lines + 1))

    def test_all_spans_are_symbol_span_instances(self) -> None:
        from ken_rag.chunking.code.language_map import SymbolSpan
        from ken_rag.chunking.code.python_ast_backend import parse

        source = FIXTURE_PATH.read_text(encoding="utf-8")
        spans = parse(source)

        assert spans
        assert all(isinstance(s, SymbolSpan) for s in spans)

    def test_syntax_error_propagates(self) -> None:
        from ken_rag.chunking.code.python_ast_backend import parse

        with pytest.raises(SyntaxError):
            parse("def broken(:\n    pass\n")
