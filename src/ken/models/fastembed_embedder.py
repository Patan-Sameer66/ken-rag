"""Optional in-process ONNX embedder (extra `ken-rag[onnx]`). Never downloads at query time."""

from __future__ import annotations

import inspect
import os
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ken.errors import KenError, ModelNotPulled
from ken.models.profiles import render
from ken.models.types import EmbedderProfile
from ken.paths import global_cache_dir

Loader = Callable[[str, Path, bool], Any]

_OFFLINE_ENV = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}


def onnx_cache_dir() -> Path:
    return global_cache_dir() / "onnx"


class FastembedEmbedder:
    def __init__(
        self,
        profile: EmbedderProfile,
        *,
        batch_size: int,
        cache_dir: Path | None = None,
        loader: Loader | None = None,
    ) -> None:
        self.profile = profile
        self._batch_size = max(1, batch_size)
        self._cache_dir = cache_dir or onnx_cache_dir()
        self._loader = loader or _load_text_embedding
        self._model: Any = None
        self._dim: int | None = None

    def dim(self) -> int:
        if self._dim is None:
            self._dim = len(self.embed_query("ken dimension probe"))
        return self._dim

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        rendered = [render(self.profile.doc_template, t) for t in texts]
        return self._embed(rendered)

    def embed_query(self, text: str) -> list[float]:
        return self._embed([render(self.profile.query_template, text)])[0]

    def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors = [[float(x) for x in v] for v in self._get_model().embed(texts, batch_size=self._batch_size)]
        if vectors and self._dim is None:
            self._dim = len(vectors[0])
        return vectors

    def _get_model(self) -> Any:
        if self._model is None:
            try:
                self._model = self._loader(self.profile.name, self._cache_dir, True)
            except ModuleNotFoundError as exc:
                raise _missing_extra() from exc
            except Exception as exc:  # fastembed raises various errors for a missing local model
                fix = f"Run `ken model pull --onnx {self.profile.name}`."
                raise ModelNotPulled(self.profile.name, fix=fix) from exc
        return self._model


def download_onnx_model(name: str, cache_dir: Path | None = None, loader: Loader | None = None) -> None:
    """Explicit, user-initiated download (`ken model pull --onnx`). The only networked path here."""
    try:
        (loader or _load_text_embedding)(name, cache_dir or onnx_cache_dir(), False)
    except ModuleNotFoundError as exc:
        raise _missing_extra() from exc


def _load_text_embedding(name: str, cache_dir: Path, offline: bool) -> Any:
    from fastembed import TextEmbedding

    kwargs: dict[str, Any] = {"model_name": name, "cache_dir": str(cache_dir)}
    if offline and "local_files_only" in inspect.signature(TextEmbedding.__init__).parameters:
        kwargs["local_files_only"] = True
    if not offline:
        return TextEmbedding(**kwargs)
    with _offline_env():
        return TextEmbedding(**kwargs)


@contextmanager
def _offline_env() -> Iterator[None]:
    previous = {k: os.environ.get(k) for k in _OFFLINE_ENV}
    os.environ.update(_OFFLINE_ENV)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _missing_extra() -> KenError:
    return KenError(
        "The ONNX backend needs the optional `fastembed` package.",
        "Install with: uv tool install 'ken-rag[onnx]'  (or set [embed].backend = \"ollama\").",
    )
