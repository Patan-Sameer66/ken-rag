"""Golden symbol extraction per bundled grammar: names, kinds, nesting and exact rows."""

from __future__ import annotations

import pytest

from ken.chunk.py_ast import extract_python_definitions
from ken.chunk.treesitter import extract_definitions
from ken.chunk.types import Definition


def flat(defs: tuple[Definition, ...], parent: str | None = None) -> list[tuple]:
    out: list[tuple] = []
    for d in defs:
        out.append((d.kind, d.name, parent or d.owner, d.start_row, d.end_row))
        out.extend(flat(d.children, d.name))
    return out


CASES = {
    "python": (
        "import os\n\n@dec\ndef f(a):\n    '''Doc.'''\n    return a\n\nclass A(B):\n    x = 1\n"
        "    def m(self):\n        pass\n\n    async def n(self): ...\n",
        [
            ("function", "f", None, 2, 5),
            ("class", "A", None, 7, 12),
            ("function", "m", "A", 9, 10),
            ("function", "n", "A", 12, 12),
        ],
    ),
    "javascript": (
        "export function f(a) { return a }\nconst g = (x) => x * 2;\nclass C {\n  m() { return 1 }\n}\n",
        [
            ("function", "f", None, 0, 0),
            ("function", "g", None, 1, 1),
            ("class", "C", None, 2, 4),
            ("function", "m", "C", 3, 3),
        ],
    ),
    "typescript": (
        "export const h = async (x: number): Promise<number> => {\n  return x\n}\ninterface I { a: string }\n"
        "namespace N { export function k() {} }\n",
        [
            ("function", "h", None, 0, 2),
            ("class", "I", None, 3, 3),
            ("namespace", "N", None, 4, 4),
            ("function", "k", "N", 4, 4),
        ],
    ),
    "tsx": ("export function App() {\n  return <div/>\n}\n", [("function", "App", None, 0, 2)]),
    "go": (
        "package m\n\ntype S struct{ a int }\n\nfunc (s *S) Get() int {\n\treturn s.a\n}\n\nfunc F() {}\n",
        [("class", "S", None, 2, 2), ("function", "Get", "S", 4, 6), ("function", "F", None, 8, 8)],
    ),
    "rust": (
        "struct P;\nimpl Display for P {\n    fn fmt(&self) {}\n}\nfn top() -> i32 { 1 }\n",
        [
            ("class", "P", None, 0, 0),
            ("class", "Display for P", None, 1, 3),
            ("function", "fmt", "Display for P", 2, 2),
            ("function", "top", None, 4, 4),
        ],
    ),
    "java": (
        "class A {\n  A() {}\n  int f() { return 1; }\n}\n",
        [("class", "A", None, 0, 3), ("function", "A", "A", 1, 1), ("function", "f", "A", 2, 2)],
    ),
    "c": (
        "struct s { int a; };\nstruct s *p;\nstatic int *f(int x) {\n  return 0;\n}\n",
        [("class", "s", None, 0, 0), ("function", "f", None, 2, 4)],
    ),
    "cpp": (
        "namespace ns {\nclass K {\n public:\n  void m() {}\n};\n}\nint K::run() { return 1; }\n",
        [
            ("namespace", "ns", None, 0, 5),
            ("class", "K", "ns", 1, 4),
            ("function", "m", "K", 3, 3),
            ("function", "K::run", None, 6, 6),
        ],
    ),
    "ruby": (
        "module M\n  class K\n    def a; end\n    def self.b; end\n  end\nend\n",
        [
            ("class", "M", None, 0, 5),
            ("class", "K", "M", 1, 4),
            ("function", "a", "K", 2, 2),
            ("function", "b", "K", 3, 3),
        ],
    ),
    "php": (
        "<?php\nfunction f() {}\nclass K {\n  public function m() {}\n}\n",
        [("function", "f", None, 1, 1), ("class", "K", None, 2, 4), ("function", "m", "K", 3, 3)],
    ),
}


@pytest.mark.parametrize("language", sorted(CASES))
def test_golden_definitions(language: str) -> None:
    source, expected = CASES[language]
    assert flat(extract_definitions(source, language)) == expected


def test_unsupported_language_returns_none() -> None:
    assert extract_definitions("fun f() = 1", "kotlin") is None
    assert extract_definitions("x", None) is None


def test_python_signature_and_docstring() -> None:
    src = 'def f(\n    a: int,\n) -> int:\n    """Add one.\n\n    More."""\n    return a\n'
    (f,) = extract_definitions(src, "python")
    assert f.signature == "def f(\n    a: int,\n) -> int:"
    assert f.doc.startswith('    """Add one.')


def test_go_receiver_owner() -> None:
    (method,) = extract_definitions("package m\nfunc (r *Repo[T]) Save() {}\n", "go")
    assert method.owner == "Repo"


def test_ast_fallback_matches_shape() -> None:
    source, expected = CASES["python"]
    assert flat(extract_python_definitions(source)) == expected
    assert extract_python_definitions("def broken(:\n") is None


def test_ast_finds_defs_inside_module_level_blocks() -> None:
    src = "try:\n    import x\nexcept ImportError:\n    def x():\n        pass\n"
    assert [d.name for d in extract_python_definitions(src)] == ["x"]
