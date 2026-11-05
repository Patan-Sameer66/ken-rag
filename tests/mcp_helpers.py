"""Shared helpers for MCP tests (importable: tests/ is on sys.path)."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from pathlib import Path

from fakes import FakeEmbedder
from ken.config import Settings, load_settings
from ken.errors import OllamaNotRunning
from ken.models.profiles import get_profile


def write_repo(root: Path) -> Path:
    (root / "auth").mkdir(parents=True)
    (root / "auth" / "tokens.py").write_text(
        "class TokenStore:\n"
        "    def getUserToken(self, user):\n"
        "        '''Return the session token for a user.'''\n"
        "        return self.tokens[user]\n\n"
        "    def revoke(self, user):\n"
        "        self.tokens.pop(user, None)\n",
        encoding="utf-8",
    )
    (root / "net.py").write_text(
        "def retry_request(fn, attempts=3):\n    '''Retry failed HTTP requests with backoff.'''\n    return fn()\n",
        encoding="utf-8",
    )
    (root / "guide.md").write_text("# Guide\n\nHow retries and backoff work for HTTP calls.\n", encoding="utf-8")
    return root


def settings_loader(**mcp_changes: object) -> Callable[[Path | None], Settings]:
    def load(root: Path | None) -> Settings:
        settings = load_settings(root, env={})
        return dataclasses.replace(settings, mcp=dataclasses.replace(settings.mcp, **mcp_changes))

    return load


def fake_embedder(settings: Settings) -> FakeEmbedder:
    return FakeEmbedder(profile=get_profile(settings.embed.model), dimension=16)


class DownEmbedder(FakeEmbedder):
    """Ollama stopped after indexing: every embedding call fails like the real client does."""

    def embed_documents(self, texts):  # type: ignore[override]
        raise OllamaNotRunning("Ollama is not running at http://localhost:11434.")

    def embed_query(self, text):  # type: ignore[override]
        raise OllamaNotRunning("Ollama is not running at http://localhost:11434.")
