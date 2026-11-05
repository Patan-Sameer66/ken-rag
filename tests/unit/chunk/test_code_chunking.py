from __future__ import annotations

from pathlib import Path

from ken.chunk.code import SPLIT_MARKER, chunk_code
from ken.chunk.window import window_spans
from ken.models.tokens import estimate_tokens

SRC_ROOT = Path(__file__).resolve().parents[3] / "src" / "ken"


def big_function(name: str = "big", lines: int = 120) -> str:
    body = "\n".join(f"    value_{i} = compute_{i}(value_{i - 1}) + {i}" for i in range(1, lines))
    return f'def {name}(arg):\n    """Big docstring."""\n{body}\n    return value_1\n'


def test_module_header_and_symbols() -> None:
    src = (
        '"""Module doc."""\nimport os\nCONSTANT = 1\n\n\ndef alpha(x):\n'
        + "".join(f"    x = x + {i}\n" for i in range(30))
        + "    return x\n\n\nclass Beta:\n    def gamma(self):\n        return 2\n"
    )
    spans = chunk_code(src, "python", 800)
    kinds = [(s.symbol_type, s.symbol_name, s.line_start, s.line_end) for s in spans]
    assert kinds == [("module", None, 1, 3), ("function", "alpha", 6, 37), ("class", "Beta", 40, 42)]


def test_big_class_splits_into_methods_without_trivial_header() -> None:
    methods = "\n".join(
        f"    def m{i}(self):\n" + "".join(f"        self.v{j} = {j}\n" for j in range(25)) for i in range(4)
    )
    spans = chunk_code(f"class Big:\n{methods}\n", "python", 200)
    assert {s.symbol_type for s in spans} == {"method"}
    assert {s.parent_symbol for s in spans} == {"Big"}
    assert [s.symbol_name for s in spans] == ["m0", "m1", "m2", "m3"]


def test_class_fields_kept_as_class_header_when_split() -> None:
    fields = "".join(f"    field_{i}: int = {i}\n" for i in range(5))
    methods = "".join(f"    def m{i}(self):\n" + "        return 1\n" * 30 for i in range(3))
    spans = chunk_code(f"class C:\n{fields}{methods}", "python", 200)
    header = [s for s in spans if s.symbol_type == "class"]
    assert len(header) == 1 and "field_0" in header[0].text and header[0].symbol_name == "C"


def test_huge_function_split_with_signature_header() -> None:
    spans = chunk_code(big_function(), "python", 200)
    assert len(spans) > 2
    assert all(s.symbol_name == "big" and s.symbol_type == "function" for s in spans)
    assert spans[0].text.startswith("def big(arg):")
    for part in spans[1:]:
        assert part.text.startswith('def big(arg):\n    """Big docstring."""\n' + SPLIT_MARKER)
    assert spans[0].line_start == 1 and spans[-1].line_end == 122
    assert all(estimate_tokens(s.text, "code") <= 200 for s in spans)


def test_tiny_adjacent_functions_are_merged() -> None:
    src = "def a():\n    return 1\n\ndef b():\n    return 2\n\ndef c():\n    return 3\n"
    (span,) = chunk_code(src, "python", 800)
    assert span.symbol_name == "a, b, c"
    assert (span.line_start, span.line_end) == (1, 8)
    assert span.text == src.rstrip("\n")


def test_merge_respects_parent_boundaries() -> None:
    src = "def a():\n    return 1\n\nclass K:\n    def b(self):\n        return 2\n"
    names = [s.symbol_name for s in chunk_code(src, "python", 800)]
    assert names == ["a", "K"]


def test_unsupported_language_falls_back_to_windows() -> None:
    src = "\n".join(f"fun f{i}() = {i}" for i in range(400))
    spans = chunk_code(src, "kotlin", 200)
    assert len(spans) > 1
    assert all(s.is_fallback and s.symbol_type is None for s in spans)
    assert spans[0].line_start == 1 and spans[-1].line_end == 400
    assert spans[1].line_start <= spans[0].line_end  # overlap


def test_window_strategy_is_not_marked_fallback() -> None:
    spans = chunk_code(big_function(), "python", 200, strategy="window")
    assert spans and not any(s.is_fallback for s in spans)
    assert all(s.symbol_name is None for s in spans)


def test_first_line_offset_for_notebook_cells() -> None:
    (span,) = chunk_code("def f():\n    return 1\n", "python", 800, first_line=41)
    assert (span.line_start, span.line_end) == (41, 42)


def test_python_syntax_error_still_chunks() -> None:
    src = "def ok():\n    return 1\n\ndef broken(:\n    pass\n"
    spans = chunk_code(src, "python", 800)
    assert spans and "def ok" in spans[0].text


def test_window_hard_cuts_single_giant_line() -> None:
    (span,) = window_spans(["x" * 100_000], 100, is_fallback=True)
    assert estimate_tokens(span.text, "code") <= 100


def test_window_trims_blank_edges_and_skips_blank_windows() -> None:
    spans = window_spans(["", "", "a = 1", "", ""], 100, is_fallback=True)
    assert [(s.line_start, s.line_end, s.text) for s in spans] == [(3, 3, "a = 1")]
    assert window_spans(["", "  "], 100, is_fallback=True) == []


def test_smoke_chunk_own_source_tree() -> None:
    """Every Python function in src/ken lands in exactly one chunk's line range; no fallbacks."""
    import ast

    for path in SRC_ROOT.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        spans = chunk_code(text, "python", 800)
        assert not any(s.is_fallback for s in spans), path
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                holders = [s for s in spans if s.line_start <= node.lineno <= s.line_end and s.symbol_type]
                assert holders, f"{path.name}:{node.lineno} {node.name} not chunked"


# -- regressions from the P3b RAG review -----------------------------------------------------------


def test_module_header_ranges_never_span_other_symbols() -> None:
    src = "import os\n\n\ndef a():\n    return os.sep\n\n\nCONSTANT = 1\n"
    spans = chunk_code(src, "python", 800)
    modules = [s for s in spans if s.symbol_type == "module"]
    assert [(m.line_start, m.line_end) for m in modules] == [(1, 1), (8, 8)]
    func = next(s for s in spans if s.symbol_name == "a")
    for m in modules:
        assert m.line_end < func.line_start or m.line_start > func.line_end


def test_leading_doc_comments_attach_to_symbol() -> None:
    js = "const x = 1;\n\n/** Fetch the user. */\nfunction getUser() {\n  return x\n}\n"
    spans = chunk_code(js, "javascript", 800)
    func = next(s for s in spans if s.symbol_name == "getUser")
    assert func.line_start == 3 and func.text.startswith("/** Fetch the user. */")
    assert all("Fetch the user" not in s.text for s in spans if s.symbol_type == "module")
    py = "# Retries failed HTTP calls.\ndef retry():\n    pass\n"
    assert chunk_code(py, "python", 800)[0].line_start == 1


def test_preprocessor_lines_are_not_doc_comments() -> None:
    src = "#include <stdio.h>\nint main(void) {\n  return 0;\n}\n"
    func = next(s for s in chunk_code(src, "c", 800) if s.symbol_name == "main")
    assert func.line_start == 2


def test_merge_never_swallows_code_between_symbols() -> None:
    src = "function a() { return 1 }\nconst c = 3;\nfunction b() { return 2 }\n"
    names = [s.symbol_name for s in chunk_code(src, "javascript", 800) if s.symbol_type == "function"]
    assert names == ["a", "b"]


def test_merge_caps_number_of_symbols() -> None:
    src = "\n\n".join(f"def f{i}():\n    return {i}" for i in range(7)) + "\n"
    spans = chunk_code(src, "python", 800)
    assert all(s.symbol_name.count(", ") < 3 for s in spans)
    assert sum(s.symbol_name.count(",") + 1 for s in spans) == 7
