from __future__ import annotations

from collections.abc import Sequence

from docqa.config import RetrieverKind, Settings
from docqa.models import Chunk
from docqa.retrieval.base import Retriever
from docqa.retrieval.bm25 import BM25Retriever
from docqa.retrieval.dense import DenseRetriever, LsaEmbedder
from docqa.retrieval.hybrid import HybridRetriever
from docqa.retrieval.rerank import CrossEncoderReranker, Reranker, RerankingRetriever


def build_retriever(
    kind: RetrieverKind, chunks: Sequence[Chunk], *, lsa_dim: int = 96
) -> Retriever:
    if kind == "bm25":
        return BM25Retriever(chunks)
    if kind == "dense":
        return DenseRetriever(chunks, LsaEmbedder(dim=lsa_dim))
    return HybridRetriever(
        [BM25Retriever(chunks), DenseRetriever(chunks, LsaEmbedder(dim=lsa_dim))]
    )


def build_reranker(settings: Settings) -> Reranker | None:
    if settings.reranker == "none":
        return None
    return CrossEncoderReranker(settings.rerank_model, cache_dir=settings.rerank_cache_dir)


def with_reranker(
    retriever: Retriever, reranker: Reranker | None, *, candidates: int = 20
) -> Retriever:
    if reranker is None:
        return retriever
    return RerankingRetriever(retriever, reranker, candidates=candidates)
