from __future__ import annotations

from collections.abc import Sequence

from docqa.config import RetrieverKind, Settings
from docqa.models import Chunk
from docqa.retrieval.base import Retriever
from docqa.retrieval.bm25 import BM25Retriever
from docqa.retrieval.dense import DenseRetriever, LsaEmbedder
from docqa.retrieval.hybrid import HybridRetriever
from docqa.retrieval.persist import IndexStore
from docqa.retrieval.rerank import CrossEncoderReranker, Reranker, RerankingRetriever


def build_retriever(
    kind: RetrieverKind,
    chunks: Sequence[Chunk],
    *,
    lsa_dim: int = 96,
    store: IndexStore | None = None,
) -> Retriever:
    """Build the first-stage retriever. With a `store`, reuse its saved index when current."""

    def bm25() -> BM25Retriever:
        return store.bm25(chunks) if store else BM25Retriever(chunks)

    def dense() -> DenseRetriever:
        return (
            store.dense(chunks, lsa_dim=lsa_dim)
            if store
            else DenseRetriever(chunks, LsaEmbedder(dim=lsa_dim))
        )

    if kind == "bm25":
        return bm25()
    if kind == "dense":
        return dense()
    return HybridRetriever([bm25(), dense()])


def build_reranker(settings: Settings) -> Reranker | None:
    if settings.reranker == "none":
        return None
    return CrossEncoderReranker(settings.rerank_model, cache_dir=settings.rerank_cache_dir)


def with_reranker(
    retriever: Retriever, reranker: Reranker | None, *, candidates: int = 10
) -> Retriever:
    if reranker is None:
        return retriever
    return RerankingRetriever(retriever, reranker, candidates=candidates)
