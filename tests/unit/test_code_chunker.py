"""Tests for chunking/code/code_chunker.py (Task 2.4) — TDD RED phase.

CodeChunker satisfies the Chunker protocol: dispatches to the AST or
tree-sitter backend based on file extension, sub-splits oversize symbol
spans, and degrades to FallbackChunker on parse failure or unknown
extension.

Run with:
    source .venv/Scripts/activate
    python -m pytest tests/unit/test_code_chunker.py -q
"""
from __future__ import annotations

from pathlib import Path

from ken_rag.chunking.code import python_ast_backend
from ken_rag.chunking.fallback_chunker import FallbackChunker
from ken_rag.domain.enums import FileType
from ken_rag.domain.models import ParsedDocument

FIXTURE_PATH = Path(__file__).parent.parent / "fakes" / "fixtures_repo" / "sample.py"


def _doc(text: str) -> ParsedDocument:
    return ParsedDocument(text=text, file_type=FileType.CODE, line_count=len(text.splitlines()))


class TestCodeChunkerSampleFixture:
    def _chunks(self):
        from ken_rag.chunking.code.code_chunker import CodeChunker

        source = FIXTURE_PATH.read_text(encoding="utf-8")
        doc = _doc(source)
        return source, CodeChunker().chunk(doc, "sample.py", "hash123")

    def test_one_chunk_per_symbol_with_correct_metadata(self) -> None:
        source, chunks = self._chunks()
        expected_spans = python_ast_backend.parse(source)

        symbol_chunks = {c.symbol_name: c for c in chunks if c.symbol_name is not None}

        for span in expected_spans:
            if span.kind == "module":
                continue
            chunk = symbol_chunks[span.name]
            assert chunk.line_start == span.line_start
            assert chunk.line_end == span.line_end
            assert chunk.chunk_kind == span.kind

        # function, class, __init__, load, save = 5 symbol chunks
        assert len(symbol_chunks) == 5

    def test_module_level_code_is_its_own_chunk_with_no_symbol(self) -> None:
        source, chunks = self._chunks()
        module_chunks = [c for c in chunks if c.chunk_kind == "module"]

        assert len(module_chunks) == 1
        assert module_chunks[0].symbol_name is None

    def test_no_orphan_lines_full_file_tiled_by_module_and_symbol_chunks(self) -> None:
        source, chunks = self._chunks()
        total_lines = len(source.splitlines())

        non_method = [c for c in chunks if c.chunk_kind != "method"]
        covered: set[int] = set()
        for c in non_method:
            covered.update(range(c.line_start, c.line_end + 1))

        assert covered == set(range(1, total_lines + 1))


class TestCodeChunkerSubsplit:
    def test_oversize_function_is_subsplit_with_shared_symbol_name(self) -> None:
        from ken_rag.chunking.code.code_chunker import CodeChunker

        body_lines = "\n".join(
            f"    value_{i} = some_function_call(argument_{i}, other_{i}, yet_another_{i})"
            for i in range(400)
        )
        source = f"def huge_function():\n{body_lines}\n"
        doc = _doc(source)

        chunks = CodeChunker().chunk(doc, "big.py", "hashabc")

        huge_chunks = [c for c in chunks if c.symbol_name == "huge_function"]
        assert len(huge_chunks) >= 2
        for c in huge_chunks:
            assert c.text.startswith("def huge_function():")
            assert c.symbol_name == "huge_function"
            assert c.chunk_kind == "function"


class TestCodeChunkerSyntaxErrorFallback:
    def test_syntax_error_degrades_to_fallback_chunker(self) -> None:
        from ken_rag.chunking.code.code_chunker import CodeChunker

        source = "def broken(:\n    pass\n"
        doc = _doc(source)

        chunks = CodeChunker().chunk(doc, "broken.py", "hashdef")
        expected = FallbackChunker().chunk(doc, "broken.py", "hashdef")

        assert [c.chunk_kind for c in chunks] == ["fallback"] * len(chunks)
        assert chunks == expected


class TestCodeChunkerUnknownExtension:
    def test_unknown_extension_delegates_to_fallback_chunker(self) -> None:
        from ken_rag.chunking.code.code_chunker import CodeChunker

        source = "some\nplain\ntext\n"
        doc = ParsedDocument(text=source, file_type=FileType.CODE, line_count=3)

        chunks = CodeChunker().chunk(doc, "file.unknownext", "hashxyz")
        expected = FallbackChunker().chunk(doc, "file.unknownext", "hashxyz")

        assert chunks == expected


class TestCodeChunkerEmptyFile:
    def test_empty_python_file_returns_empty_list(self) -> None:
        from ken_rag.chunking.code.code_chunker import CodeChunker

        doc = _doc("")
        chunks = CodeChunker().chunk(doc, "empty.py", "hashempty")

        assert chunks == []


class TestCodeChunkerIntegration:
    def test_end_to_end_ingest_produces_symbol_chunk_for_parse_config(self, tmp_path: Path) -> None:
        from ken_rag.chunking.code.code_chunker import CodeChunker
        from ken_rag.chunking.registry import ChunkerRegistry
        from ken_rag.parsing.registry import ParserRegistry
        from ken_rag.parsing.text_parser import TextParser
        from ken_rag.pipeline.ingest import IngestPipeline
        from tests.fakes.fake_embedder import FakeEmbedder
        from tests.fakes.fake_meta import FakeMetadataStore
        from tests.fakes.in_memory_store import InMemoryVectorStore

        source = FIXTURE_PATH.read_text(encoding="utf-8")
        target = tmp_path / "sample.py"
        target.write_text(source, encoding="utf-8")

        registry = ChunkerRegistry.default()
        registry.register(FileType.CODE, CodeChunker())

        # ParserRegistry leaves FileType.CODE unwired by design (a later phase
        # wires it via cli/context.py); TextParser already sets file_type from
        # the path's extension via detect_file_type, so it works unmodified as
        # the CODE parser for this test. Build the registry directly (its
        # constructor takes a plain mapping) rather than touching registry.py.
        text_parser = TextParser()
        parser_registry = ParserRegistry(
            {
                FileType.TXT: text_parser,
                FileType.MD: text_parser,
                FileType.CODE: text_parser,
                FileType.PDF: None,
                FileType.UNKNOWN: None,
            }
        )

        embedder = FakeEmbedder()
        store = InMemoryVectorStore()
        meta = FakeMetadataStore()
        ingest = IngestPipeline(
            parser_registry=parser_registry,
            chunker_registry=registry,
            embedder=embedder,
            vector_store=store,
            metadata_store=meta,
        )

        ingest.run(tmp_path)

        results = store.search_text("parse_config", k=10)
        symbol_names = {r.chunk.symbol_name for r in results}

        assert "parse_config" in symbol_names
