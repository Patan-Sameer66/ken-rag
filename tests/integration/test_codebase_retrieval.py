"""Retrieval-quality validation on a real repo (Phase 2 Task 2.5).

Proves the FULL hybrid `RetrievalPipeline` (dense + keyword, RRF-fused) — not
just raw substring search — surfaces the exact symbol chunk for a literal
identifier query, when code-aware chunking (`CodeChunker`) is wired in.

This is a validation checkpoint, not a new unit-test surface: it wires real
chunkers + a real (fake-backed) ingest/retrieval stack against a small sample
repo and asserts on end-to-end retrieval quality, mirroring the wiring in
`tests/unit/test_code_chunker.py::TestCodeChunkerIntegration` but exercising
`RetrievalPipeline.retrieve` instead of raw `store.search_text`.
"""
from __future__ import annotations

from pathlib import Path

from ken_rag.chunking.code.code_chunker import CodeChunker
from ken_rag.chunking.registry import ChunkerRegistry
from ken_rag.domain.enums import FileType
from ken_rag.parsing.registry import ParserRegistry
from ken_rag.parsing.text_parser import TextParser
from ken_rag.pipeline.ingest import IngestPipeline
from ken_rag.retrieval.pipeline import RetrievalPipeline
from ken_rag.retrieval.stages import DenseStage, KeywordStage
from tests.fakes.fake_embedder import FakeEmbedder
from tests.fakes.fake_meta import FakeMetadataStore
from tests.fakes.in_memory_store import InMemoryVectorStore

FIXTURE_PATH = Path(__file__).parent.parent / "fakes" / "fixtures_repo" / "sample.py"

# k=5: small enough to prove the target symbol lands near the top (not just
# "somewhere in the index"), large enough to comfortably fit the handful of
# symbol chunks (module, parse_config, ConfigLoader, __init__, load, save)
# produced from this one-file sample repo.
_K = 5


def _build_retrieval_pipeline(tmp_path: Path) -> RetrievalPipeline:
    """Ingest the sample repo fixture into a fresh fake-backed stack.

    Wires `CodeChunker` for FileType.CODE (the Phase 2 seam) and `TextParser`
    for TXT/MD/CODE, then runs `IngestPipeline` and returns a hybrid
    `RetrievalPipeline` (dense + keyword) over the resulting store.
    """
    source = FIXTURE_PATH.read_text(encoding="utf-8")
    (tmp_path / "sample.py").write_text(source, encoding="utf-8")

    chunker_registry = ChunkerRegistry.default()
    chunker_registry.register(FileType.CODE, CodeChunker())

    text_parser = TextParser()
    parser_registry = ParserRegistry.default()
    parser_registry.register(FileType.CODE, text_parser)

    embedder = FakeEmbedder()
    store = InMemoryVectorStore()
    meta = FakeMetadataStore()

    ingest = IngestPipeline(
        parser_registry=parser_registry,
        chunker_registry=chunker_registry,
        embedder=embedder,
        vector_store=store,
        metadata_store=meta,
    )
    indexed = ingest.run(tmp_path)
    assert indexed == 1  # sanity: the one-file sample repo was indexed

    return RetrievalPipeline(
        stages=[DenseStage(embedder=embedder, store=store), KeywordStage(store=store)]
    )


class TestCodebaseRetrievalQuality:
    """Hybrid retrieval + code-aware chunking surface exact symbol matches."""

    def test_query_for_function_name_surfaces_its_symbol_chunk(
        self, tmp_path: Path
    ) -> None:
        retrieval = _build_retrieval_pipeline(tmp_path)

        results = retrieval.retrieve("parse_config", k=_K)

        symbol_names = {r.chunk.symbol_name for r in results}
        assert "parse_config" in symbol_names

    def test_query_for_class_and_method_names_surface_their_symbol_chunks(
        self, tmp_path: Path
    ) -> None:
        retrieval = _build_retrieval_pipeline(tmp_path)

        class_results = retrieval.retrieve("ConfigLoader", k=_K)
        method_results = retrieval.retrieve("load", k=_K)

        class_symbol_names = {r.chunk.symbol_name for r in class_results}
        method_symbol_names = {r.chunk.symbol_name for r in method_results}

        assert "ConfigLoader" in class_symbol_names
        assert "load" in method_symbol_names
