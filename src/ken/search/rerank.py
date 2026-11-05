"""Opt-in cross-encoder reranking of the top hybrid candidates (fastembed, in-process ONNX).

The model is downloaded only by an explicit `ken model pull --onnx <name>`; at query time it loads
strictly offline. Any failure (extra not installed, model not pulled) leaves the fused order intact
and adds a note — reranking never makes search fail.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol

from ken.errors import KenError, ModelNotPulled
from ken.models.fastembed_embedder import _missing_extra, _offline_env, onnx_cache_dir

RERANK_TOP = 30  # candidates scored by the cross-encoder (spec v3 C.5)
RERANK_DOC_CHARS = 2000  # cross-encoders see ~512 tokens; longer text only costs time

Loader = Callable[[str, Path, bool], Any]


class Reranker(Protocol):
    def score(self, query: str, documents: Sequence[str]) -> list[float]: ...


class FastembedReranker:
    def __init__(self, model: str, *, cache_dir: Path | None = None, loader: Loader | None = None) -> None:
        self.model = model
        self._cache_dir = cache_dir or onnx_cache_dir()
        self._loader = loader or _load_cross_encoder
        self._encoder: Any = None
        self._error: KenError | None = None  # a failed load is not retried on every query
        self._lock = threading.Lock()

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        encoder = self._get()
        try:
            scores = [float(s) for s in encoder.rerank(query, list(documents))]
        except Exception as exc:  # onnxruntime raises many unrelated types
            raise KenError(f"Reranking failed ({self.model}): {exc}") from exc
        if len(scores) != len(documents):
            raise KenError(f"Reranker returned {len(scores)} scores for {len(documents)} documents.")
        return scores

    def _get(self) -> Any:
        with self._lock:
            if self._error is not None:
                raise self._error
            if self._encoder is None:
                try:
                    self._encoder = self._load()
                except KenError as exc:
                    self._error = exc
                    raise
            return self._encoder

    def _load(self) -> Any:
        try:
            return self._loader(self.model, self._cache_dir, True)
        except ModuleNotFoundError as exc:
            raise _missing_extra() from exc
        except KenError:
            raise
        except (OSError, ValueError) as exc:
            raise ModelNotPulled(self.model, fix=f"Run `ken model pull --onnx {self.model}`.") from exc
        except Exception as exc:
            raise KenError(f"Could not load reranker '{self.model}': {exc}") from exc


def download_reranker(model: str, cache_dir: Path | None = None, loader: Loader | None = None) -> None:
    """Explicit, user-initiated download (`ken model pull --onnx`)."""
    try:
        (loader or _load_cross_encoder)(model, cache_dir or onnx_cache_dir(), False)
    except ModuleNotFoundError as exc:
        raise _missing_extra() from exc


_CACHE: dict[str, FastembedReranker] = {}
_CACHE_LOCK = threading.Lock()


def get_reranker(model: str) -> Reranker:
    """One loaded cross-encoder per model per process (long-lived `ken mcp` / `ken chat`)."""
    with _CACHE_LOCK:
        if model not in _CACHE:
            _CACHE[model] = FastembedReranker(model)
        return _CACHE[model]


def rerank_order(query: str, documents: Sequence[str], reranker: Reranker) -> list[tuple[int, float]]:
    """(original index, score) for every document, best first. Ties keep the original (fused) order."""
    scores = reranker.score(query, [d[:RERANK_DOC_CHARS] for d in documents])
    return sorted(enumerate(scores), key=lambda item: (-item[1], item[0]))


def _load_cross_encoder(name: str, cache_dir: Path, offline: bool) -> Any:
    if not offline:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        return TextCrossEncoder(model_name=name, cache_dir=str(cache_dir))
    with _offline_env():
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        return TextCrossEncoder(model_name=name, cache_dir=str(cache_dir), local_files_only=True)
