"""Embedder protocol + Ollama implementation. The only path from text to vectors."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Protocol, runtime_checkable

from ken.config import Settings
from ken.errors import OllamaRequestFailed
from ken.log import get_logger
from ken.models.ollama import OllamaClient
from ken.models.profiles import get_profile, render
from ken.models.types import EmbedderProfile


class InvalidEmbedding(OllamaRequestFailed):
    """Ollama answered, but the vectors are unusable; retrying smaller batches cannot help."""


_log = get_logger("models.embedder")
DIM_PROBE_TEXT = "ken dimension probe"


@runtime_checkable
class Embedder(Protocol):
    profile: EmbedderProfile

    def dim(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class OllamaEmbedder:
    """Batched `/api/embed` calls with bounded concurrency. Applies the profile's templates."""

    backend = "ollama"

    def __init__(
        self,
        client: OllamaClient,
        profile: EmbedderProfile,
        *,
        batch_size: int,
        concurrency: int,
        keep_alive: str,
        owns_client: bool = False,
    ) -> None:
        self.profile = profile
        self._client = client
        self._owns_client = owns_client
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

    def close(self) -> None:
        """Close the HTTP client if this embedder created it (factory-built instances do)."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> OllamaEmbedder:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        """Embed one batch; if Ollama times out or fails on it, split it in half and retry the halves.

        Slow machines (CPU-only, larger embedders) can need minutes per batch; splitting finishes instead of
        leaving the whole index keyword-only. A single text that still fails raises (and is reported).
        """
        try:
            return self._post_batch(batch)
        except InvalidEmbedding:  # deterministic model/server problem: splitting only multiplies the wait
            raise
        except OllamaRequestFailed:
            if len(batch) == 1:
                raise
            middle = len(batch) // 2
            _log.info("embedding batch of %d failed; retrying as %d + %d", len(batch), middle, len(batch) - middle)
            return self._embed_batch(batch[:middle]) + self._embed_batch(batch[middle:])

    def _post_batch(self, batch: list[str]) -> list[list[float]]:
        payload = {"model": self.model, "input": batch, "keep_alive": self._keep_alive, "truncate": True}
        data = self._client.post("/api/embed", payload, model=self.model)
        vectors = data.get("embeddings")
        if not isinstance(vectors, list) or len(vectors) != len(batch):
            got = len(vectors) if isinstance(vectors, list) else "none"
            raise OllamaRequestFailed(f"Ollama returned {got} embeddings for {len(batch)} inputs ({self.model})")
        try:
            floats = [[float(x) for x in v] for v in vectors]
        except (TypeError, ValueError) as exc:
            raise InvalidEmbedding(f"Ollama returned a malformed embedding ({self.model})") from exc
        return [self._checked(v) for v in floats]

    def _checked(self, vector: list[float]) -> list[float]:
        if not vector:
            raise InvalidEmbedding(f"Ollama returned an empty embedding ({self.model})")
        if self._dim is None:
            self._dim = len(vector)
        elif len(vector) != self._dim:
            raise InvalidEmbedding(f"Embedding size changed from {self._dim} to {len(vector)} ({self.model})")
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
        owns_client=client is None,
    )
