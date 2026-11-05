from __future__ import annotations

import random
from pathlib import Path

import pytest

from fakes import FakeEmbedder
from ken.answer.context import (
    MIN_TRUNCATED_LINES,
    ContextPiece,
    build_context,
    context_budget,
    count_tokens,
    pack,
)
from ken.config import load_settings
from ken.models.profiles import get_profile
from ken.search.symbols import find_symbol
from ken.store.indexer import add_folder


def _piece(rng: random.Random, n: int) -> ContextPiece:
    lines = ["".join(rng.choice("abcdef xyz_()") for _ in range(rng.randint(0, 90))) for _ in range(rng.randint(1, 60))]
    start = rng.randint(1, 500)
    outline = "\n".join(f"  L{i}: def f{i}()" for i in range(rng.randint(0, 15)))
    return ContextPiece(
        rel_path=f"f{rng.randint(0, 4)}.py",
        location=f"f.py:{start}-{start + len(lines) - 1}",
        line_start=start,
        line_end=start + len(lines) - 1,
        symbol=rng.choice([None, "A.b", f"sym{n}"]),
        language=rng.choice([None, "python"]),
        body="\n".join(lines),
        outline=outline,
    )


def test_pack_never_exceeds_budget_random() -> None:
    rng = random.Random(1234)
    for _ in range(400):
        pieces = [_piece(rng, n) for n in range(rng.randint(0, 25))]
        budget = rng.choice([0, 1, 10, 50, rng.randint(0, 6000)])
        packed = pack(pieces, budget)
        assert count_tokens(packed.render()) <= budget
        order = [pieces.index(b.piece) for b in packed.blocks]
        assert order == sorted(order)  # rank order kept
        for block in packed.blocks:
            if block.truncated:
                assert len(block.body.split("\n")) >= MIN_TRUNCATED_LINES
            else:
                assert block.body == block.piece.body
        assert [b.text.split("]")[0] for b in packed.blocks] == [f"### [{i}" for i in range(1, len(packed.blocks) + 1)]


def test_pack_prefers_chunks_then_outlines() -> None:
    body = "\n".join(f"line {i}" for i in range(10))
    piece = ContextPiece("a.py", "a.py:1-10", 1, 10, "A.m", "python", body, outline="Outline of A:\n  L1: class A:")
    roomy = pack([piece], 10_000)
    assert roomy.blocks[0].with_outline and "Outline of A" in roomy.render()
    just_chunk = count_tokens(roomy.blocks[0].text.replace("Outline of A:\n  L1: class A:\n", ""))
    tight = pack([piece], just_chunk)
    assert tight.blocks and not tight.blocks[0].with_outline and not tight.blocks[0].truncated


def test_contained_duplicates_are_skipped_not_dropped() -> None:
    outer = ContextPiece("a.py", "a.py:1-20", 1, 20, "A", "python", "x\n" * 19 + "x")
    inner = ContextPiece("a.py", "a.py:5-8", 5, 8, "A.m", "python", "x\nx\nx\nx")
    packed = pack([outer, inner], 10_000)
    assert len(packed.blocks) == 1 and packed.dropped == 0


def test_context_budget() -> None:
    assert context_budget(8192, 1024, 500) == 6668
    assert context_budget(100, 1024, 0) == 0


@pytest.fixture
def indexed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    (tmp_path / "store.py").write_text(
        "import os\n\n\nclass Store:\n    def get(self, key):\n        return self.data[key]\n\n"
        "    def put(self, key, value):\n        self.data[key] = value\n\n\ndef helper():\n    return 1\n",
        encoding="utf-8",
    )
    settings = load_settings(env={})
    index, _ = add_folder(tmp_path, settings, FakeEmbedder(profile=get_profile(settings.embed.model)))
    return index


def test_build_context_small_to_big(indexed) -> None:
    results = find_symbol(indexed, "Store.put")
    packed = build_context(indexed, results, 2000)
    text = packed.render()
    assert "store.py:8-9" in text and "self.data[key] = value" in text
    assert "Outline of Store:" in text and "→L8: def put(self, key, value):" in text
    assert "L5: def get(self, key):" in text
    top = build_context(indexed, find_symbol(indexed, "helper"), 2000).render()
    assert "Outline of store.py:" in top and "L4: class Store:" in top


def test_truncated_block_cites_lines_sent() -> None:
    body = "\n".join(f"line number {i} with some padding text" for i in range(40))
    piece = ContextPiece("a.py", "a.py:10-49", 10, 49, None, "python", body)
    budget = count_tokens(pack([piece], 10_000).render()) // 3
    block = pack([piece], budget).blocks[0]
    assert block.truncated
    sent = block.body.count("\n") + 1
    assert block.text.startswith(f"### [1] a.py:10-{10 + sent - 1}\n")


def test_split_merged_symbols() -> None:
    from ken.answer.context import split_merged

    assert split_merged([("a, b, c", 1, 9), ("Cls", 10, 20)]) == [
        ("a", 1, 9),
        ("b", 1, 9),
        ("c", 1, 9),
        ("Cls", 10, 20),
    ]


def test_outline_window_keeps_hit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    source = "".join(
        f"def function_number_{i}(alpha, beta, gamma):\n    total = alpha + beta + gamma\n"
        f"    total = total * {i} + 1\n    return total - {i}\n\n\n"
        for i in range(70)
    )
    (tmp_path / "many.py").write_text(source, encoding="utf-8")
    settings = load_settings(env={})
    index, _ = add_folder(tmp_path, settings, FakeEmbedder(profile=get_profile(settings.embed.model)))
    text = build_context(index, find_symbol(index, "function_number_65"), 20_000).render()
    assert "→L" in text and "def function_number_65" in text.split("```")[0]
    assert "earlier" in text
