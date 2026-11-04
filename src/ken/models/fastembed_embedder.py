"""Optional in-process ONNX embedder (extra `ken-rag[onnx]`). Never downloads at query time."""

from __future__ import annotations

import inspect
import os
import threading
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
_ENV_LOCK = threading.Lock()


def onnx_cache_dir() -> Path:
    return global_cache_dir() / "onnx"


class FastembedEmbedder:
    backend = "onnx"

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
        self._model_lock = threading.Lock()
        self._dim: int | None = None

    def dim(self) -> int:
        if self._dim is None:
            self._dim = len(self.embed_query("ken dimension probe"))
        return self._dim

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._embed([render(self.profile.doc_template, t) for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._embed([render(self.profile.query_template, text)])[0]

    def close(self) -> None:
        self._model = None

    def _embed(self, texts: list[str]) -> list[list[float]]:
        model = self._get_model()
        try:
            vectors = [[float(x) for x in v] for v in model.embed(texts, batch_size=self._batch_size)]
        except Exception as exc:  # onnxruntime raises many unrelated types
            raise KenError(f"ONNX embedding failed ({self.profile.name}): {exc}") from exc
        if vectors and self._dim is None:
            self._dim = len(vectors[0])
        return vectors

    def _get_model(self) -> Any:
        with self._model_lock:
            if self._model is None:
                self._model = self._load()
            return self._model

    def _load(self) -> Any:
        name = self.profile.name
        try:
            return self._loader(name, self._cache_dir, True)
        except ModuleNotFoundError as exc:
            raise _missing_extra() from exc
        except KenError:
            raise
        except (OSError, ValueError) as exc:  # huggingface_hub's LocalEntryNotFoundError is both
            raise ModelNotPulled(name, fix=f"Run `ken model pull --onnx {name}`.") from exc
        except Exception as exc:
            raise KenError(f"Could not load ONNX model '{name}': {exc}") from exc


def download_onnx_model(name: str, cache_dir: Path | None = None, loader: Loader | None = None) -> None:
    """Explicit, user-initiated download (`ken model pull --onnx`). The only networked path here."""
    try:
        (loader or _load_text_embedding)(name, cache_dir or onnx_cache_dir(), False)
    except ModuleNotFoundError as exc:
        raise _missing_extra() from exc


def _load_text_embedding(name: str, cache_dir: Path, offline: bool) -> Any:
    if not offline:
        from fastembed import TextEmbedding

        return TextEmbedding(model_name=name, cache_dir=str(cache_dir))
    with _offline_env():  # set before importing: huggingface_hub reads these at import time
        from fastembed import TextEmbedding

        if "local_files_only" not in inspect.signature(TextEmbedding.__init__).parameters:
            raise KenError(
                "The installed fastembed cannot run strictly offline.",
                "Upgrade it: uv tool install --upgrade 'ken-rag[onnx]'.",
            )
        return TextEmbedding(model_name=name, cache_dir=str(cache_dir), local_files_only=True)


@contextmanager
def _offline_env() -> Iterator[None]:
    with _ENV_LOCK:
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
