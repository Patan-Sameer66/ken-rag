"""Sub-splitting for oversize code symbol spans (Task 2.4).

subsplit_body(...) — window a SymbolSpan's body lines into pieces that each
                      fit a token budget, with the span's header text
                      prepended to every piece so each sub-chunk stays
                      self-contained (still shows the signature it belongs to).

Design notes
------------
* The header is prepended to every returned piece, so the *effective* token
  budget available for body lines on each piece is
  ``max_tokens - estimate_tokens(header)``. If the header alone consumes (or
  exceeds) the full budget, we still reserve a small floor of the budget for
  body lines so windows never come out empty (a header-only chunk would be
  useless and could infinite-loop the packing).
* Lines are packed greedily: as many whole body lines as fit under the
  effective budget go into one piece before starting a new one. A single body
  line that by itself exceeds the effective budget is still emitted alone
  (we do not split mid-line) — this mirrors `prose_chunker.py`'s handling of
  an oversize single sentence.
* Returned line ranges are 1-indexed and are the ACTUAL line numbers of each
  piece within the original file (not the whole span's range repeated) —
  contiguous and non-overlapping, together covering `line_start..line_end`.
"""
from __future__ import annotations

from ken_rag.chunking.base import estimate_tokens

# Minimum body-token budget reserved per piece, even if the header alone
# would consume (or exceed) max_tokens. Keeps windows from becoming empty.
_MIN_BODY_BUDGET = 20


def subsplit_body(
    header_text: str,
    body_lines: list[str],
    *,
    line_start: int,
    max_tokens: int,
) -> list[tuple[str, int, int]]:
    """Window *body_lines* into header-prefixed pieces under *max_tokens*.

    Parameters
    ----------
    header_text:
        The symbol's header (e.g. `SymbolSpan.header_text`), prepended to
        every returned piece so each is self-contained.
    body_lines:
        The source lines making up the span's body, in file order. The first
        element corresponds to file line *line_start* (1-indexed).
    line_start:
        The 1-indexed line number of `body_lines[0]` in the original file.
    max_tokens:
        The total token budget for a single piece, INCLUDING the header's
        own token cost (the header is prepended to every piece).

    Returns
    -------
    A list of ``(chunk_text, piece_line_start, piece_line_end)`` tuples.
    ``chunk_text`` is ``header_text + "\\n" + <windowed body lines joined
    with "\\n">``. ``piece_line_start``/``piece_line_end`` are the 1-indexed
    line range of that piece within the original file. Ranges across pieces
    are contiguous, non-overlapping, and together cover
    ``line_start .. line_start + len(body_lines) - 1``.
    """
    if not body_lines:
        return [(header_text, line_start, line_start)]

    header_tokens = estimate_tokens(header_text)
    body_budget = max(max_tokens - header_tokens, _MIN_BODY_BUDGET)

    pieces: list[tuple[str, int, int]] = []
    current_lines: list[str] = []
    current_start = line_start

    def _flush(end_line: int) -> None:
        if not current_lines:
            return
        text = header_text + "\n" + "\n".join(current_lines)
        pieces.append((text, current_start, end_line))

    line_no = line_start
    for line in body_lines:
        candidate = current_lines + [line]
        candidate_tokens = estimate_tokens("\n".join(candidate))

        if candidate_tokens > body_budget and current_lines:
            _flush(line_no - 1)
            current_lines = []
            current_start = line_no

        current_lines.append(line)
        line_no += 1

    _flush(line_no - 1)

    return pieces
