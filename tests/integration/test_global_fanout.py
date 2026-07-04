"""Integration test: build_context fans out to other registered project roots.

Project A is the "current" project (built via build_context pointed at its
db_path). Project B is a completely separate project, indexed independently
and registered in the shared GlobalRegistry. A query run through project A's
build_context should surface a chunk that only exists in project B's index —
proving the fan-out wiring in cli/context.py works end-to-end.

Both stores are real on-disk LanceVectorStore/LanceMetadataStore instances
(FanOutRetriever always opens stores by path, so it cannot see anything
passed via build_context's `overrides` for "other" roots). The `embedder`
override uses the same FakeEmbedder instance for both ingestion and querying,
per tests/fakes/fake_embedder.py's deterministic hashing scheme, so dense
similarity is meaningful; the `generator` is also faked to avoid needing a
live Ollama daemon.
"""
from __future__ import annotations

from pathlib import Path

from ken_rag.cli.context import build_context
from ken_rag.config.settings import Settings
from ken_rag.registry.global_registry import GlobalRegistry
from tests.fakes.fake_embedder import FakeEmbedder
from tests.fakes.fake_generator import FakeGenerator

_PROJECT_B_UNIQUE_SYMBOL = "compute_frobnication_index"

_PROJECT_A_FILE = """def hello_world():
    return "hello"
"""

_PROJECT_B_FILE = f"""def {_PROJECT_B_UNIQUE_SYMBOL}(x):
    return x * 42
"""


def test_query_from_project_a_finds_chunk_only_indexed_in_project_b(tmp_path):
    project_a = tmp_path / "project-a"
    project_b = tmp_path / "project-b"
    project_a.mkdir()
    project_b.mkdir()
    (project_a / "main.py").write_text(_PROJECT_A_FILE, encoding="utf-8")
    (project_b / "utils.py").write_text(_PROJECT_B_FILE, encoding="utf-8")

    shared_embedder = FakeEmbedder(model_name="fake-embed")

    # Ingest project A via a real build_context (real on-disk LanceDB store).
    settings_a = Settings.default(project_a)
    ctx_a = build_context(
        settings_a,
        overrides={
            "embedder": shared_embedder,
            "generator": FakeGenerator(tokens=["ok"], expected_num_ctx=settings_a.num_ctx),
        },
    )
    ctx_a.ingest.run(project_a)

    # Ingest project B via its own real build_context.
    settings_b = Settings.default(project_b)
    ctx_b = build_context(
        settings_b,
        overrides={
            "embedder": shared_embedder,
            "generator": FakeGenerator(tokens=["ok"], expected_num_ctx=settings_b.num_ctx),
        },
    )
    ctx_b.ingest.run(project_b)

    # Register both roots in the shared registry (KEN_GLOBAL_REGISTRY is
    # already redirected to a tmp path by the autouse conftest fixture).
    registry = GlobalRegistry.open_default()
    registry.register(project_a)
    registry.register(project_b)

    # Rebuild project A's context AFTER registration, so build_context sees
    # project B as an "other root" and wires in the FanOutRetriever.
    ctx_a_with_fanout = build_context(
        settings_a,
        overrides={
            "embedder": shared_embedder,
            "generator": FakeGenerator(tokens=["ok"], expected_num_ctx=settings_a.num_ctx),
        },
    )

    results = ctx_a_with_fanout.query._retrieval.retrieve(
        _PROJECT_B_UNIQUE_SYMBOL, k=5
    )

    matched_paths = [Path(r.chunk.file_path).name for r in results]
    assert "utils.py" in matched_paths, (
        f"Expected utils.py (project B) among fan-out results, got {matched_paths}"
    )
