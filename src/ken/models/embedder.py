"""Embedder protocol + Ollama implementation. The only path from text to vectors."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Protocol, runtime_checkable

from ken.config import Settings
from ken.errors import OllamaRequestFailed
from ken.models.ollama import OllamaClient
from ken.models.profiles import get_profile, render
from ken.models.types import EmbedderProfile

DIM_PROBE_TEXT = "ken dimension probe"


@runtime_checkable
class Embedder(Protocol):
    profile: EmbedderProfile

    def dim(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class OllamaEmbedder:
    """Batched `/api/embed` calls with bounded concurrency. Applies the profile's templates."""

    def __init__(
        self,
        client: OllamaClient,
        profile: EmbedderProfile,
        *,
        batch_size: int,
        concurrency: int,
        keep_alive: str,
    ) -> None:
        self.profile = profile
        self._client = client
        self._batch_size = max(1, batch_size)
        self._concurrency = max(1, concurrency)
        self._keep_alive = keep_alive
        self._dim: int | None = None

    @property
    def model(self) -> str:
        return self.profile.name

    def dim(self) -> int:
        if self._dim is None:
            self._embed_batch([render(self.profile.doc_template, DIM_PROBE_TEXT)])
        assert self._dim is not None
        return self._dim

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        rendered = [render(self.profile.doc_template, t) for t in texts]
        batches = [rendered[i : i + self._batch_size] for i in range(0, len(rendered), self._batch_size)]
        workers = min(self._concurrency, len(batches))
        if workers == 1:
            results = [self._embed_batch(b) for b in batches]
        else:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ken-embed") as pool:
                results = list(pool.map(self._embed_batch, batches))  # map preserves order
        return [vector for batch in results for vector in batch]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_batch([render(self.profile.query_template, text)])[0]

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        payload = {"model": self.model, "input": batch, "keep_alive": self._keep_alive, "truncate": True}
        data = self._client.post("/api/embed", payload, model=self.model)
        vectors = data.get("embeddings")
        if not isinstance(vectors, list) or len(vectors) != len(batch):
            got = len(vectors) if isinstance(vectors, list) else "none"
            raise OllamaRequestFailed(f"Ollama returned {got} embeddings for {len(batch)} inputs ({self.model})")
        return [self._checked([float(x) for x in v]) for v in vectors]

    def _checked(self, vector: list[float]) -> list[float]:
        if not vector:
            raise OllamaRequestFailed(f"Ollama returned an empty embedding ({self.model})")
        if self._dim is None:
            self._dim = len(vector)
        elif len(vector) != self._dim:
            raise OllamaRequestFailed(f"Embedding size changed from {self._dim} to {len(vector)} ({self.model})")
        return vector


def create_embedder(settings: Settings, client: OllamaClient | None = None) -> Embedder:
    """Build the configured embedder. The profile always comes from the profile registry."""
    profile = get_profile(settings.embed.model, settings.embedder_profiles)
    if settings.embed.backend == "onnx":
        from ken.models.fastembed_embedder import FastembedEmbedder

        return FastembedEmbedder(profile, batch_size=settings.embed.batch_size)
    return OllamaEmbedder(
        client or OllamaClient.from_settings(settings.ollama),
        profile,
        batch_size=settings.embed.batch_size,
        concurrency=settings.embed.concurrency,
        keep_alive=settings.ollama.keep_alive,
    )
