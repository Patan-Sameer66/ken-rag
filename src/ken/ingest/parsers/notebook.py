"""Jupyter notebooks: markdown + code cell sources (outputs dropped), percent-format cell markers.

Text layout (each non-empty cell, in order, separated by a blank line):

    # %% [markdown]          <- marker line, at line_start - 1
    <cell source lines>      <- (cell_no, line_start, line_end), 1-based inclusive

Marker is `# %% [markdown]` or `# %% [code]`; P3b reads it to route markdown -> prose, code -> code.
`cell_no` is the 1-based position in the notebook (empty/raw cells keep their number but emit nothing).
"""

from __future__ import annotations

import json
from typing import Any

from ken.errors import ParseError
from ken.ingest.parsers.text import decode_text
from ken.ingest.parsers.types import Parsed
from ken.ingest.read import normalize

MARKERS = {"markdown": "# %% [markdown]", "code": "# %% [code]"}
DEFAULT_LANGUAGE = "python"


def parse_notebook(rel_path: str, data: bytes) -> Parsed:
    nb = _load(rel_path, data)
    lines: list[str] = []
    cells: list[tuple[int, int, int]] = []
    for number, cell in enumerate(nb["cells"], start=1):
        marker = MARKERS.get(cell.get("cell_type", "")) if isinstance(cell, dict) else None
        body = _source(cell).strip("\n") if marker else ""
        if not body.strip():
            continue
        if lines:
            lines.append("")
        lines.append(marker)  # type: ignore[arg-type]
        start = len(lines) + 1
        lines.extend(body.split("\n"))
        cells.append((number, start, len(lines)))
    text = "\n".join(lines) + ("\n" if lines else "")
    return Parsed(text=text, kind="notebook", language=notebook_language(nb), cells=tuple(cells))


def notebook_language(nb: dict[str, Any]) -> str:
    meta = nb.get("metadata") if isinstance(nb.get("metadata"), dict) else {}
    for section, key in (("kernelspec", "language"), ("language_info", "name")):
        value = meta.get(section, {}).get(key) if isinstance(meta.get(section), dict) else None
        if isinstance(value, str) and value.strip():
            return value.strip().lower()
    return DEFAULT_LANGUAGE


def _load(rel_path: str, data: bytes) -> dict[str, Any]:
    try:
        nb = json.loads(decode_text(rel_path, data))
    except json.JSONDecodeError as exc:
        raise ParseError(f"{rel_path}: invalid notebook JSON ({exc})", "The notebook is skipped.") from exc
    if not isinstance(nb, dict) or not isinstance(nb.get("cells"), list):
        raise ParseError(f"{rel_path}: not a Jupyter notebook (no cells list)", "The notebook is skipped.")
    return nb


def _source(cell: dict[str, Any]) -> str:
    src = cell.get("source", "")
    if isinstance(src, list):
        src = "".join(s for s in src if isinstance(s, str))
    return normalize(src) if isinstance(src, str) else ""
