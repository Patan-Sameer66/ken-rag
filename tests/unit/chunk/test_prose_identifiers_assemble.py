from __future__ import annotations

import dataclasses
import itertools
import re
from pathlib import Path

import pytest

from ken.chunk.assemble import chunk_file
from ken.chunk.context_header import HEADER_RESERVE_TOKENS, file_imports, relevant_imports
from ken.chunk.identifiers import expansions, identifier_parts, search_text
from ken.chunk.prose import prose_spans
from ken.config import load_settings
from ken.ingest.types import SourceFile
from ken.models.profiles import get_profile
from ken.models.tokens import estimate_tokens

PROFILE = get_profile("nomic-embed-text")


def source(rel: str, text: str, kind: str = "code", language: str | None = "python", **kw) -> SourceFile:
    return SourceFile(rel, Path(rel), language, kind, text, "h", 0.0, kw.get("pages"), kw.get("cells"))


def settings(**chunk):
    base = load_settings(env={})
    return dataclasses.replace(base, chunk=dataclasses.replace(base.chunk, **chunk)) if chunk else base


# -- identifiers ---------------------------------------------------------------------------------


def test_identifier_parts() -> None:
    assert identifier_parts("getUserToken") == ["get", "user", "token"]
    assert identifier_parts("parse_config") == ["parse", "config"]
    assert identifier_parts("HTTPServerError2") == ["http", "server", "error2"]
    assert identifier_parts("plain") == ["plain"]


def test_split_identifiers_exact_contract() -> None:
    assert expansions("getUserToken parse_config a.b.c") == [
        "get", "user", "token", "getusertoken", "parse", "config", "parseconfig",
    ]


def test_dotted_paths_expand_per_segment() -> None:
    words = expansions("self.userId = HTTPServer.getUserToken()")
    assert "userid" in words and "getusertoken" in words and "httpserver" in words
    assert not any(w.startswith("self") for w in words)


def test_camel_and_snake_meet_in_search_text() -> None:
    camel, snake = search_text("def getUserToken(): ..."), search_text("def get_user_token(): ...")
    for text in (camel, snake):
        assert "getusertoken" in text and re.search(r"\buser\b", text)
    assert search_text("Hello World") == "hello world"


# -- prose ---------------------------------------------------------------------------------------


def long_doc(sections: int = 4, paragraphs: int = 6) -> str:
    out = []
    for s in range(sections):
        out.append(f"## Section {s}\n")
        for p in range(paragraphs):
            out.append(" ".join(f"Sentence {s}.{p}.{i} explains the retry policy clearly." for i in range(8)) + "\n")
    return "\n".join(out)


def test_prose_never_cuts_mid_sentence_and_respects_cap() -> None:
    spans = prose_spans(long_doc(), 200)
    assert len(spans) > 3
    for span in spans:
        assert estimate_tokens(span.text) <= 200
        assert span.text.rstrip().endswith((".", "clearly.")) or span.text.lstrip().startswith("##")
        assert span.symbol_type == "doc" and span.symbol_name.startswith("Section")


def test_prose_overlap_within_10_to_15_percent() -> None:
    spans = prose_spans(long_doc(sections=1, paragraphs=40), 300, overlap=0.12)
    for a, b in itertools.pairwise(spans):
        shared = set(a.text.split("\n\n")) & set(b.text.split("\n\n"))
        shared_tokens = sum(estimate_tokens(s) for s in shared)
        assert shared_tokens <= 0.15 * 300


def test_heading_starts_new_chunk_without_overlap() -> None:
    spans = prose_spans(long_doc(sections=3, paragraphs=3), 800)
    starts = [s.text.split("\n")[0] for s in spans]
    assert starts == ["## Section 0", "## Section 1", "## Section 2"]


def test_fenced_code_block_kept_whole() -> None:
    doc = "# Title\n\nIntro.\n\n```python\ndef f():\n\n    return 1\n```\n\nOutro.\n"
    (span,) = prose_spans(doc, 800)
    assert "def f():\n\n    return 1" in span.text


def test_giant_sentence_hard_split() -> None:
    spans = prose_spans("word " * 5000, 100)
    assert len(spans) > 10 and all(estimate_tokens(s.text) <= 100 for s in spans)


# -- headers -------------------------------------------------------------------------------------


def test_relevant_imports_only() -> None:
    imports = file_imports("import os\nfrom jose import jwt\nimport json\n\ndef f(): pass\n")
    assert imports == ("import os", "from jose import jwt", "import json")
    assert relevant_imports(imports, "return jwt.decode(token)") == ["from jose import jwt"]


# -- assembly ------------------------------------------------------------------------------------


def test_code_chunk_fields_and_header() -> None:
    src = "from jose import jwt\n\nclass Auth:\n    def verify_token(self, token):\n        return jwt.decode(token)\n"
    header_chunk, chunk = chunk_file(source("auth.py", src), settings(), PROFILE).chunks
    assert header_chunk.symbol_type == "module" and header_chunk.text == "from jose import jwt"
    assert chunk.symbol_name == "Auth" and chunk.symbol_type == "class"
    assert chunk.embed_text.startswith("File: auth.py (python)\nSymbol: Auth (class)\nImports: from jose import jwt")
    assert chunk.embed_text.endswith(chunk.text)
    assert "verifytoken" in chunk.search_text and "auth" in chunk.search_text
    assert len(chunk.chunk_id) == 32 and len(chunk.chunk_hash) == 64


def test_headers_off_embeds_raw_text() -> None:
    (chunk,) = chunk_file(source("a.py", "def f():\n    return 1\n"), settings(use_headers=False), PROFILE).chunks
    assert chunk.embed_text == chunk.text


def test_header_reserve_keeps_embed_text_under_cap() -> None:
    body = "\n".join(f"    x{i} = y{i} + z{i}" for i in range(400))
    result = chunk_file(source("big.py", f"def big():\n{body}\n"), settings(), PROFILE)
    cap = min(800, int(PROFILE.max_input_tokens * 0.8))
    assert all(estimate_tokens(c.embed_text, "code") <= cap + HEADER_RESERVE_TOKENS // 4 for c in result.chunks)


def test_chunk_ids_stable_and_hash_tracks_embed_text() -> None:
    src = source("a.py", "def f():\n    return 1\n")
    first, second = chunk_file(src, settings(), PROFILE), chunk_file(src, settings(), PROFILE)
    assert first == second
    other = chunk_file(source("b.py", src.text), settings(), PROFILE)
    assert other.chunks[0].chunk_id != first.chunks[0].chunk_id


def test_duplicate_chunks_in_file_dropped() -> None:
    para = "Same paragraph repeated exactly here."
    doc = f"# A\n\n{para}\n\n" + "x " * 900 + f"\n\n# A\n\n{para}\n"
    texts = [c.text for c in chunk_file(source("d.md", doc, "prose", "markdown"), settings(), PROFILE).chunks]
    assert len(texts) == len(set(texts))


def test_secret_spans_dropped_with_warning_and_no_value() -> None:
    key = "AKIA" + "ABCDEFGHIJKLMNOP"
    src = f"def safe():\n    return 1\n\n\ndef leaky():\n    k = '{key}'\n" + "    pass\n" * 20
    result = chunk_file(source("cfg.py", src), settings(), PROFILE)
    assert all(key not in c.text for c in result.chunks)
    assert any(c.symbol_name and "safe" in c.symbol_name for c in result.chunks)
    assert result.warnings and key not in result.warnings[0] and "cfg.py:6" in result.warnings[0]


def test_unsupported_language_marks_fallback() -> None:
    result = chunk_file(source("a.kt", "fun main() = println(1)\n", language="kotlin"), settings(), PROFILE)
    assert result.used_fallback and all(c.is_fallback for c in result.chunks)


def test_pdf_chunks_carry_page_numbers() -> None:
    page1, page2 = "First page text. " * 30, "Second page words. " * 30
    text = f"{page1}\n\n{page2}"
    pages = ((1, 0, len(page1)), (2, len(page1) + 2, len(text)))
    result = chunk_file(source("doc.pdf", text, "pdf", None, pages=pages), settings(max_tokens=100), PROFILE)
    assert {c.page_start for c in result.chunks} == {1, 2}
    assert all(c.page_start <= c.page_end for c in result.chunks)


def test_notebook_routes_cells_and_keeps_numbers() -> None:
    text = "# %% [markdown]\n# Title\nSome notes.\n\n# %% [code]\nimport os\ndef f():\n    return os.sep\n"
    cells = ((1, 2, 3), (3, 6, 8))
    result = chunk_file(source("n.ipynb", text, "notebook", "python", cells=cells), settings(), PROFILE)
    by_cell = {c.cell: c for c in result.chunks}
    assert by_cell[1].symbol_type == "doc" and by_cell[1].line_start == 2
    assert any(c.cell == 3 and c.symbol_name == "f" and c.line_start == 7 for c in result.chunks)


@pytest.mark.parametrize("model", ["all-minilm", "qwen3-embedding:0.6b", "unknown-embedder"])
def test_cap_follows_embedder_window(model: str) -> None:
    profile = get_profile(model)
    body = "\n".join(f"    v{i} = {i}" for i in range(600))
    result = chunk_file(source("w.py", f"def w():\n{body}\n"), settings(), profile)
    cap = min(800, int(profile.max_input_tokens * 0.8))
    assert all(estimate_tokens(c.text, "code") <= cap for c in result.chunks)


# -- regressions from the P3b RAG review -----------------------------------------------------------


def test_prose_overlap_never_exceeds_cap() -> None:
    doc = "\n\n".join(("Short line here. " * 3) if i % 2 else ("Long paragraph text. " * 40) for i in range(30))
    assert all(estimate_tokens(s.text) <= 150 for s in prose_spans(doc, 150, overlap=0.15))


def test_oversized_fence_keeps_newlines() -> None:
    code = "\n".join(f"line_{i} = value_{i}.attr!" for i in range(300))
    spans = prose_spans(f"# Code\n\n```python\n{code}\n```\n", 200)
    assert len(spans) > 1
    assert all("\n" in s.text for s in spans)
    assert any("line_150 = value_150.attr!\nline_151" in s.text for s in spans)


def test_chunk_ids_survive_insertion_and_duplicates_kept() -> None:
    body = "def keep():\n    return 'stable'\n" + "    x = 1\n" * 0
    before = chunk_file(source("m.py", "import os\n\n\n" + body), settings(), PROFILE).chunks
    after = chunk_file(source("m.py", "import os\nimport sys\n\n\n" + body), settings(), PROFILE).chunks
    keep_before = next(c for c in before if c.symbol_name == "keep")
    keep_after = next(c for c in after if c.symbol_name == "keep")
    assert keep_before.chunk_hash == keep_after.chunk_hash and keep_before.chunk_id == keep_after.chunk_id
    twin = "def twin():\n    return 1\n" + "    # pad\n" * 0
    big = "\n\n\n".join([twin.replace("return 1", "return 1  # " + "x" * 300)] * 2)
    copies = [c for c in chunk_file(source("t.py", big), settings(), PROFILE).chunks if c.symbol_name == "twin"]
    assert len(copies) == 2 and copies[0].chunk_id != copies[1].chunk_id


@pytest.mark.parametrize(
    ("imports_src", "chunk", "expected"),
    [
        ("use std::collections::HashMap;\n", "let m: HashMap<u8, u8>;", ["use std::collections::HashMap;"]),
        ("import os.path\n", "os.path.join(a)", ["import os.path"]),
        ('import (\n\t"fmt"\n\tstrs "strings"\n)\n', "fmt.Println(strs.ToUpper(x))",
         ['import "fmt"', 'import strs "strings"']),
    ],
)
def test_import_relevance_across_languages(imports_src: str, chunk: str, expected: list[str]) -> None:
    assert relevant_imports(file_imports(imports_src), chunk) == expected


def test_prose_lines_are_not_imports() -> None:
    assert file_imports("from the docs we learn things\nuse it wisely\npackage main\n") == ()
