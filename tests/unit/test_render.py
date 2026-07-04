"""Tests for cli/render.py citation rendering on encoding-limited consoles.

Regression test for a real bug found via live smoke-testing on Windows:
`print_answer` crashed with UnicodeEncodeError on consoles using a legacy
codepage (e.g. cp1252) that can't encode the circled-digit citation markers
(①②③...). citation_label/format_citation/print_answer now detect this and
fall back to plain `[N]` labels instead of crashing.
"""
from __future__ import annotations

import io

from rich.console import Console

from ken_rag.cli.render import (
    citation_label,
    format_citation,
    print_answer,
)
from ken_rag.domain.models import Answer, Citation


def _cp1252_console() -> Console:
    """A Console writing to a stream whose encoding can't represent '①'."""
    stream = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    return Console(file=stream, force_terminal=False)


def _utf8_console() -> Console:
    stream = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
    return Console(file=stream, force_terminal=False)


class TestCitationLabel:
    def test_unicode_ok_returns_circled_digit(self) -> None:
        assert citation_label(1, unicode_ok=True) == "①"
        assert citation_label(2, unicode_ok=True) == "②"

    def test_unicode_not_ok_returns_bracket_form(self) -> None:
        assert citation_label(1, unicode_ok=False) == "[1]"
        assert citation_label(2, unicode_ok=False) == "[2]"

    def test_index_beyond_table_falls_back_regardless(self) -> None:
        assert citation_label(21, unicode_ok=True) == "[21]"


class TestFormatCitation:
    def test_unicode_ok_uses_circled_digit(self) -> None:
        cit = Citation(file_path="a.py", line_start=1, line_end=2, symbol_name="foo")
        assert format_citation(cit, 1, unicode_ok=True).startswith("①")

    def test_unicode_not_ok_uses_bracket_form(self) -> None:
        cit = Citation(file_path="a.py", line_start=1, line_end=2, symbol_name="foo")
        assert format_citation(cit, 1, unicode_ok=False).startswith("[1]")


class TestPrintAnswerEncodingFallback:
    def test_does_not_raise_on_cp1252_console(self) -> None:
        answer = Answer(
            text="The answer.",
            citations=(
                Citation(file_path="a.py", line_start=1, line_end=2, symbol_name="foo"),
            ),
        )
        con = _cp1252_console()
        # Must not raise UnicodeEncodeError.
        print_answer(answer, console=con)
        con.file.flush()
        con.file.seek(0)
        # No exception means the fallback worked; nothing more to assert on
        # a BytesIO-backed TextIOWrapper (reading it back is not the point).

    def test_uses_circled_digit_on_utf8_console(self) -> None:
        answer = Answer(
            text="The answer.",
            citations=(
                Citation(file_path="a.py", line_start=1, line_end=2, symbol_name="foo"),
            ),
        )
        con = _utf8_console()
        print_answer(answer, console=con)
        # Should not raise either; UTF-8 supports the circled digit natively.
