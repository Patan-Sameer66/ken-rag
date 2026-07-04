# conftest.py — shared fixtures for the ken-rag test suite.
# Concrete fakes and factories are defined here or in tests/fakes/.
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolate_global_registry(tmp_path, monkeypatch):
    """Redirect KEN_GLOBAL_REGISTRY to a tmp path for every test.

    This is a safety net: once GlobalRegistry is wired into build_context
    and ken add, nothing in the test suite must ever read or write the
    real ~/.ken/registry.json on the developer's machine.
    """
    fake_registry_path = tmp_path / ".ken-test-registry" / "registry.json"
    monkeypatch.setenv("KEN_GLOBAL_REGISTRY", str(fake_registry_path))
