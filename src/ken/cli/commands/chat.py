"""`ken chat` — full-screen Textual chat (P11)."""

from __future__ import annotations

import typer

from ken.cli.context import get_app_context
from ken.errors import NoIndex
from ken.models.embedder import create_embedder
from ken.models.llm import create_llm
from ken.store.db import Index


def chat(ctx: typer.Context) -> None:
    """Open the interactive chat UI."""
    from ken.tui.app import ChatApp  # Textual is only imported for this command
    from ken.tui.session import ChatSession

    app = get_app_context(ctx)
    if app.root is None:
        raise NoIndex("No ken index here or in any parent folder.")
    settings = app.settings
    index = Index.open(app.root, settings)
    embedder = create_embedder(settings)
    try:
        llm = create_llm(settings)
        try:
            llm.info()  # fail fast (Ollama down / model not pulled) before the full-screen UI opens
            ChatApp(ChatSession(index, embedder, llm, settings)).run()
        finally:
            llm.close()
    finally:
        getattr(embedder, "close", lambda: None)()
