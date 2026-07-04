"""Tests for chunking/code/subsplit.py (Task 2.4) — TDD RED phase.

subsplit windows a SymbolSpan's body lines into token-budget-sized pieces,
each prefixed with the span's header text so every piece is self-contained.

Run with:
    source .venv/Scripts/activate
    python -m pytest tests/unit/test_subsplit.py -q
"""
from __future__ import annotations


class TestSubsplitBody:
    def test_body_that_fits_in_one_window_returns_single_piece(self) -> None:
        from ken_rag.chunking.code.subsplit import subsplit_body

        header = "def small():"
        body_lines = ["    x = 1", "    y = 2", "    return x + y"]

        pieces = subsplit_body(header, body_lines, line_start=1, max_tokens=800)

        assert len(pieces) == 1
        text, line_start, line_end = pieces[0]
        assert text.startswith(header)
        assert line_start == 1
        assert line_end == 3

    def test_large_body_splits_into_multiple_pieces_each_with_header(self) -> None:
        from ken_rag.chunking.code.subsplit import subsplit_body

        header = "def huge():"
        # Each line ~5 tokens (4 words * 0.75 ~ 3, but let's make it bigger).
        body_lines = [f"    value_{i} = some_function_call(argument_{i}, other_{i})" for i in range(400)]

        pieces = subsplit_body(header, body_lines, line_start=10, max_tokens=800)

        assert len(pieces) >= 2
        for text, _line_start, _line_end in pieces:
            assert text.startswith(header)

    def test_line_ranges_are_contiguous_non_overlapping_and_cover_full_range(self) -> None:
        from ken_rag.chunking.code.subsplit import subsplit_body

        header = "def huge():"
        body_lines = [f"    value_{i} = some_function_call(argument_{i}, other_{i})" for i in range(400)]
        line_start = 10
        line_end = line_start + len(body_lines) - 1

        pieces = subsplit_body(header, body_lines, line_start=line_start, max_tokens=800)

        assert len(pieces) >= 2

        # Contiguous, non-overlapping, in order.
        covered: list[int] = []
        prev_end = line_start - 1
        for _text, piece_start, piece_end in pieces:
            assert piece_start == prev_end + 1, "pieces must be contiguous with no gaps/overlaps"
            assert piece_start <= piece_end
            covered.extend(range(piece_start, piece_end + 1))
            prev_end = piece_end

        assert covered == list(range(line_start, line_end + 1))
        assert prev_end == line_end

    def test_never_produces_zero_line_windows_even_with_huge_header(self) -> None:
        from ken_rag.chunking.code.subsplit import subsplit_body

        # A header so large it would exceed max_tokens on its own.
        header = "def f(" + ", ".join(f"arg_{i}: int" for i in range(500)) + "):"
        body_lines = ["    return 1", "    # padding line one", "    # padding line two"]

        pieces = subsplit_body(header, body_lines, line_start=1, max_tokens=50)

        assert len(pieces) >= 1
        for _text, piece_start, piece_end in pieces:
            assert piece_end >= piece_start  # never zero/negative-length windows
