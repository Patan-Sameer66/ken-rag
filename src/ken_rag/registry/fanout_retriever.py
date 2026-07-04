"""FanOutRetriever — merges the current project's index with other registered
project indexes via RRF fusion.

Satisfies the ``Retriever`` protocol (duck-typed): ``retrieve(query, k)``.
Opening "other" project stores is best-effort and silent about individual
root failures — this is a deliberate design choice, not error-hiding: a
registered root may have been deleted since registration, may have been
built with an incompatible embedder, or may simply fail to open for any
number of environmental reasons. None of that should ever prevent the
primary (current-project) leg of retrieval from succeeding. The primary
leg is NOT wrapped in any try/except — if it fails, that's a real error
and should surface normally, exactly as it did before this feature existed.
"""
from __future__ import annotations

from pathlib import Path

from ken_rag.config.paths import db_path
from ken_rag.domain.models import RetrievedChunk
from ken_rag.domain.protocols import Embedder, Retriever
from ken_rag.retrieval.fusion import rrf_fuse
from ken_rag.retrieval.pipeline import RetrievalPipeline
from ken_rag.retrieval.stages import DenseStage, KeywordStage

_META_EMBEDDER_KEY = "embedder_name"


class FanOutRetriever:
    """Retriever that fans a query out to the primary index plus other roots.

    Parameters
    ----------
    primary:
        The current project's already-built retrieval pipeline (or anything
        satisfying the ``Retriever`` protocol).
    other_roots:
        Other registered project roots to also search. The current root is
        assumed to already be excluded by the caller.
    embedder:
        The current embedder, reused to embed queries against every other
        root's store (and to check embedder compatibility via its
        ``model_name``).
    embed_dim:
        Vector dimension, needed to open other roots' LanceDB stores.
    """

    def __init__(
        self,
        primary: Retriever,
        other_roots: list[Path],
        embedder: Embedder,
        embed_dim: int,
    ) -> None:
        self._primary = primary
        self._other_roots = other_roots
        self._embedder = embedder
        self._embed_dim = embed_dim

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        """Fan the query out to the primary index plus every reachable other root."""
        rankings: list[list[RetrievedChunk]] = [self._primary.retrieve(query, k)]

        for root in self._other_roots:
            pipeline = self._try_build_pipeline(root)
            if pipeline is not None:
                rankings.append(pipeline.retrieve(query, k))

        return rrf_fuse(rankings, top_k=k)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _try_build_pipeline(self, root: Path) -> RetrievalPipeline | None:
        """Best-effort: open *root*'s store and build a retrieval pipeline for it.

        Returns None (skip this root) whenever the root's index doesn't
        exist, is built with an incompatible embedder, or fails to open for
        any reason. This is intentional graceful degradation for a
        best-effort merge across possibly-stale external projects — not a
        substitute for proper error handling on the primary path.
        """
        lancedb_dir = db_path(root)
        if not lancedb_dir.exists():
            return None

        try:
            from ken_rag.store.lancedb_store import LanceVectorStore
            from ken_rag.store.metadata_store import LanceMetadataStore

            store = LanceVectorStore.open_or_create(str(lancedb_dir), self._embed_dim)
            meta = LanceMetadataStore.open_or_create(str(lancedb_dir))

            stored_embedder_name = meta.get(_META_EMBEDDER_KEY)
            if (
                stored_embedder_name is not None
                and stored_embedder_name != self._embedder.model_name
            ):
                return None

            return RetrievalPipeline(
                stages=[
                    DenseStage(embedder=self._embedder, store=store),
                    KeywordStage(store=store),
                ]
            )
        except Exception:
            return None
