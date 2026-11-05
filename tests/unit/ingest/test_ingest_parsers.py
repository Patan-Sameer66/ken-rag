from __future__ import annotations

import json
from pathlib import Path

import pytest

from ken.errors import ParseError
from ken.ingest import parsers

FIXTURES = Path(__file__).parents[2] / "fixtures" / "ingest"


@pytest.mark.parametrize(
    ("rel", "kind", "language"),
    [
        ("src/app.py", "code", "python"),
        ("web/App.tsx", "code", "tsx"),
        ("web/a.ts", "code", "typescript"),
        ("web/a.mjs", "code", "javascript"),
        ("cmd/main.go", "code", "go"),
        ("lib.rs", "code", "rust"),
        ("Main.java", "code", "java"),
        ("x.c", "code", "c"),
        ("x.h", "code", "c"),
        ("x.hpp", "code", "cpp"),
        ("x.cc", "code", "cpp"),
        ("x.rb", "code", "ruby"),
        ("x.php", "code", "php"),
        ("Dockerfile", "code", "dockerfile"),
        ("README.md", "prose", "markdown"),
        ("notes.txt", "prose", "text"),
        ("docs/guide.rst", "prose", "rst"),
        ("LICENSE", "prose", "text"),
        ("paper.pdf", "pdf", None),
        ("nb.ipynb", "notebook", "python"),
        ("SRC/APP.PY", "code", "python"),
    ],
)
def test_detect(rel: str, kind: str, language: str | None) -> None:
    assert parsers.detect(rel) == (kind, language)


@pytest.mark.parametrize("rel", ["logo.png", "data.csv", "archive.zip", "Makefile.bak", "noext"])
def test_detect_unsupported(rel: str) -> None:
    assert parsers.detect(rel) is None


def test_parse_code_normalizes() -> None:
    parsed = parsers.parse("a.py", b"x = 1\r\ny = 2\r\n")
    assert parsed.text == "x = 1\ny = 2\n"
    assert (parsed.kind, parsed.language, parsed.pages, parsed.cells) == ("code", "python", None, None)


def test_parse_markdown() -> None:
    parsed = parsers.parse("README.md", b"# Title\n\nBody\n")
    assert (parsed.kind, parsed.language) == ("prose", "markdown")
    assert parsed.text == "# Title\n\nBody\n"


def test_parse_pdf_two_pages() -> None:
    parsed = parsers.parse("two_pages.pdf", (FIXTURES / "two_pages.pdf").read_bytes())
    assert parsed.kind == "pdf"
    assert [p[0] for p in parsed.pages or ()] == [1, 2]
    texts = [parsed.text[a:b] for _, a, b in parsed.pages or ()]
    assert texts == ["Page one talks about alpha retrieval.", "Page two talks about beta ranking."]


def test_parse_broken_pdf_raises() -> None:
    with pytest.raises(ParseError):
        parsers.parse("bad.pdf", b"%PDF-1.4\nnot really a pdf")


def test_parse_notebook_three_cells() -> None:
    parsed = parsers.parse("three_cells.ipynb", (FIXTURES / "three_cells.ipynb").read_bytes())
    assert (parsed.kind, parsed.language) == ("notebook", "python")
    assert "OUTPUT-SHOULD-NOT-BE-INDEXED" not in parsed.text
    lines = parsed.text.split("\n")
    cells = parsed.cells or ()
    assert [c[0] for c in cells] == [1, 2, 3]
    bodies = ["\n".join(lines[a - 1 : b]) for _, a, b in cells]
    assert bodies == [
        "# Loading data\nWe read the CSV first.",
        "rows = [1, 2, 3]\nprint(len(rows))",
        "def count(rows):\n    return len(rows)",
    ]
    markers = [lines[a - 2] for _, a, _ in cells]
    assert markers == ["# %% [markdown]", "# %% [code]", "# %% [code]"]


def test_notebook_language_from_metadata() -> None:
    nb = {
        "cells": [{"cell_type": "code", "source": "x <- 1", "metadata": {}}],
        "metadata": {"kernelspec": {"language": "R"}},
    }
    assert parsers.parse("r.ipynb", json.dumps(nb).encode()).language == "r"


def test_notebook_skips_empty_cells_but_keeps_numbering() -> None:
    nb = {
        "cells": [
            {"cell_type": "code", "source": "", "metadata": {}},
            {"cell_type": "raw", "source": "raw text", "metadata": {}},
            {"cell_type": "code", "source": "y = 2", "metadata": {}},
        ],
        "metadata": {},
    }
    parsed = parsers.parse("n.ipynb", json.dumps(nb).encode())
    assert [c[0] for c in parsed.cells or ()] == [3]


@pytest.mark.parametrize("data", [b"{not json", b"[1, 2]", b'{"cells": 5}'])
def test_broken_notebook_raises(data: bytes) -> None:
    with pytest.raises(ParseError):
        parsers.parse("bad.ipynb", data)


def test_unsupported_parse_raises() -> None:
    with pytest.raises(ParseError):
        parsers.parse("logo.png", b"\x89PNG")


def test_deeply_nested_notebook_json_is_parse_error() -> None:
    with pytest.raises(ParseError):
        parsers.parse("evil.ipynb", b"[" * 100_000)


def test_pdf_page_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    from ken.ingest.parsers import pdf

    monkeypatch.setattr(pdf, "MAX_PAGES", 1)
    with pytest.raises(ParseError, match="pages"):
        parsers.parse("two_pages.pdf", (FIXTURES / "two_pages.pdf").read_bytes())


def test_pdf_text_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    from ken.ingest.parsers import pdf

    monkeypatch.setattr(pdf, "MAX_TEXT_CHARS", 10)
    with pytest.raises(ParseError, match="text"):
        parsers.parse("two_pages.pdf", (FIXTURES / "two_pages.pdf").read_bytes())
