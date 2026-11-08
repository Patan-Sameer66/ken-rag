"""M1: PDFs are parsed in a killable child process with a wall-clock timeout."""

from __future__ import annotations

import multiprocessing
import os
import time
from pathlib import Path

import pdf_extractors
import pytest

from ken.config import load_settings
from ken.errors import ParseError
from ken.ingest import parsers
from ken.ingest.parsers import pdf
from ken.ingest.parsers.isolated import IsolatedRunner
from ken.ingest.walker import walk

FIXTURES = Path(__file__).parents[2] / "fixtures" / "ingest"
TWO_PAGES = (FIXTURES / "two_pages.pdf").read_bytes()


def test_slow_pdf_is_killed_after_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pdf, "_EXTRACTOR", pdf_extractors.slow)
    monkeypatch.setattr(pdf, "PARSE_TIMEOUT_S", 3.0)  # includes child start-up (spawn + imports)
    started = time.perf_counter()
    with pytest.raises(ParseError, match="took too long"):
        parsers.parse("hostile.pdf", TWO_PAGES)
    assert time.perf_counter() - started < 15.0
    assert multiprocessing.active_children() == []


def test_crashing_parser_is_a_parse_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pdf, "_EXTRACTOR", pdf_extractors.crash)
    with pytest.raises(ParseError, match="stopped unexpectedly"):
        parsers.parse("crash.pdf", TWO_PAGES)


def test_child_output_never_reaches_our_stdout(monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture) -> None:
    monkeypatch.setattr(pdf, "_EXTRACTOR", pdf_extractors.noisy)
    monkeypatch.setattr(pdf, "MAX_TEXT_CHARS", 1234)  # limits travel as arguments (spawn re-imports)
    parsed = parsers.parse("noisy.pdf", TWO_PAGES)
    assert f"stdout={os.devnull}" in parsed.text
    assert "limits=2000,1234" in parsed.text
    captured = capfd.readouterr()
    assert pdf_extractors.LEAK not in captured.out
    assert pdf_extractors.LEAK not in captured.err


def test_child_is_reused_and_replaced_after_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    parsers.parse("a.pdf", TWO_PAGES)
    first = pdf._RUNNER.child_pid()
    parsers.parse("b.pdf", TWO_PAGES)
    assert first is not None and pdf._RUNNER.child_pid() == first  # no spawn per PDF
    with monkeypatch.context() as patched:
        patched.setattr(pdf, "_EXTRACTOR", pdf_extractors.slow)
        patched.setattr(pdf, "PARSE_TIMEOUT_S", 0.5)
        with pytest.raises(ParseError, match="took too long"):
            parsers.parse("c.pdf", TWO_PAGES)
    assert pdf._RUNNER.child_pid() is None
    assert parsers.parse("d.pdf", TWO_PAGES).kind == "pdf"  # a fresh child takes over
    assert pdf._RUNNER.child_pid() not in (None, first)


def test_runner_recycles_child_after_max_jobs() -> None:
    runner = IsolatedRunner(max_jobs=2)
    try:
        assert runner.run(pdf_extractors.echo, ("x",), 30.0) == ("ok", "x")
        pid = runner.child_pid()
        assert runner.run(pdf_extractors.echo, ("y",), 30.0) == ("ok", "y")
        assert runner.child_pid() is None and pid is not None  # stopped after its 2nd job
    finally:
        runner.close()


def test_text_cap_stops_inside_a_page(monkeypatch: pytest.MonkeyPatch) -> None:
    class Page:
        def extract_text(self, visitor_text) -> str:
            for _ in range(1000):
                visitor_text("x" * 10, None, None, None, 0)
            raise AssertionError("extraction should have stopped at the cap")

    with pytest.raises(ParseError, match="exceeds 50 characters"):
        pdf._page_text(Page(), budget=50, max_chars=50)


def test_real_pdf_still_parses_in_child() -> None:
    parsed = parsers.parse("two_pages.pdf", TWO_PAGES)
    assert parsed.kind == "pdf" and len(parsed.pages or ()) == 2


def test_walker_reports_timed_out_pdf_as_skip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pdf, "_EXTRACTOR", pdf_extractors.slow)
    monkeypatch.setattr(pdf, "PARSE_TIMEOUT_S", 3.0)
    (tmp_path / "doc.pdf").write_bytes(TWO_PAGES)
    (tmp_path / "main.py").write_text("def main():\n    return 1\n", encoding="utf-8")
    skips: list[tuple[str, str]] = []
    files = [f.rel_path for f in walk(tmp_path, load_settings(tmp_path, env={}), lambda r, why: skips.append((r, why)))]
    assert files == ["main.py"]
    assert ("doc.pdf", "parse error: doc.pdf: PDF took too long to parse") in skips
