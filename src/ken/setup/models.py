"""Model presence + explicit downloads (`ken setup`, `ken model pull`). The only networked model paths."""

from __future__ import annotations

from collections.abc import Callable, Iterable

from ken.config import Settings
from ken.errors import KenError
from ken.models.ollama import OllamaClient

PullProgress = Callable[[str, int | None, int | None], None]  # (status, completed bytes, total bytes)
RERANK_HINT = "rerank"


def normalize(name: str) -> str:
    """Ollama treats `x` and `x:latest` as the same model."""
    name = name.strip()
    return name if ":" in name else f"{name}:latest"


def has_model(installed: Iterable[str], name: str) -> bool:
    wanted = normalize(name)
    return any(normalize(n) == wanted for n in installed)


def pull_ollama(client: OllamaClient, model: str, progress: PullProgress | None = None) -> None:
    """Stream `/api/pull` until success. Raises KenError on failure (never half-succeeds silently)."""
    report = progress or (lambda status, done, total: None)
    finished = False
    for event in client.stream("/api/pull", {"model": model, "stream": True}, model=model):
        status = str(event.get("status", ""))
        report(status, _int(event.get("completed")), _int(event.get("total")))
        finished = finished or status == "success"
    if not finished:
        raise KenError(f"Pulling '{model}' ended before Ollama reported success.", f"Retry `ollama pull {model}`.")


def is_reranker(name: str, settings: Settings) -> bool:
    return name == settings.search.rerank_model or RERANK_HINT in name.lower()


def pull_onnx(name: str, settings: Settings) -> str:
    """Download an ONNX embedder or cross-encoder into the global cache. Returns "reranker" | "embedder"."""
    if is_reranker(name, settings):
        from ken.search.rerank import download_reranker

        download_reranker(name)
        return "reranker"
    from ken.models.fastembed_embedder import download_onnx_model

    download_onnx_model(name)
    return "embedder"


def _int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None
