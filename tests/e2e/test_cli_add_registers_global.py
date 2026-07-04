"""E2E: ``ken add`` registers the current project root in the global registry.

The autouse fixture in tests/conftest.py already redirects KEN_GLOBAL_REGISTRY
to a tmp path for every test, so calling GlobalRegistry.open_default() here is
safe and never touches the real ~/.ken/registry.json.
"""
from __future__ import annotations

from typer.testing import CliRunner

from ken_rag.cli import app as app_module
from ken_rag.cli.context import build_context
from ken_rag.config.settings import Settings
from ken_rag.registry.global_registry import GlobalRegistry
from tests.fakes.fake_embedder import FakeEmbedder
from tests.fakes.fake_generator import FakeGenerator
from tests.fakes.fake_meta import FakeMetadataStore
from tests.fakes.in_memory_store import InMemoryVectorStore

runner = CliRunner()

_DOC = """# Notes

Some content to index.
"""


def test_add_registers_root_in_global_registry(tmp_path, monkeypatch):
    (tmp_path / "notes.md").write_text(_DOC, encoding="utf-8")

    settings = Settings.default(tmp_path)
    ctx = build_context(
        settings,
        overrides={
            "embedder": FakeEmbedder(model_name="nomic-embed-text"),
            "generator": FakeGenerator(tokens=["ok"], expected_num_ctx=8192),
            "vector_store": InMemoryVectorStore(),
            "metadata_store": FakeMetadataStore(),
        },
    )
    monkeypatch.setattr(app_module, "build_context", lambda settings, **kw: ctx)

    result = runner.invoke(app_module.app, ["add", str(tmp_path)])
    assert result.exit_code == 0, result.output

    roots = GlobalRegistry.open_default().list_roots()
    assert tmp_path.resolve() in roots
