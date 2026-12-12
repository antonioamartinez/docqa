"""Second-stage reranking with a cross-encoder.

The first stage (BM25, LSA or hybrid) scores the query and each passage independently, which
is fast but blind to how the words of one relate to the other. A cross-encoder reads the
query and a passage together and scores the pair, which is more accurate and far slower. So
it only sees the first stage's top candidates and reorders them.

`CrossEncoderReranker` runs a small ONNX model on CPU through fastembed, an optional
dependency (`uv sync --extra rerank`). The model downloads on first use and is cached.
Anything with a `name` and a `score` method can stand in for it, which is how the tests run
without a model.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Protocol

from docqa.models import Chunk, ScoredChunk
from docqa.observability import tracer
from docqa.retrieval.base import Retriever

DEFAULT_RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"


class Reranker(Protocol):
    name: str

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """Return one relevance score per passage; higher means more relevant."""
        ...


class PairScorer(Protocol):
    """The slice of fastembed's `TextCrossEncoder` this module uses."""

    def rerank(
        self, query: str, documents: Iterable[str], batch_size: int = 64
    ) -> Iterable[float]: ...


class CrossEncoderReranker:
    name = "cross-encoder"

    def __init__(
        self,
        model: str = DEFAULT_RERANK_MODEL,
        *,
        cache_dir: Path | None = None,
        batch_size: int = 32,
        encoder: PairScorer | None = None,
    ) -> None:
        self.model = model
        self.cache_dir = cache_dir
        self.batch_size = batch_size
        self._encoder = encoder

    def _load(self) -> PairScorer:
        if self._encoder is None:
            try:
                from fastembed.rerank.cross_encoder import TextCrossEncoder
            except ImportError as exc:  # pragma: no cover - depends on the environment
                raise RuntimeError(
                    "the cross-encoder reranker needs the 'rerank' extra: uv sync --extra rerank"
                ) from exc
            cache = str(self.cache_dir) if self.cache_dir else None
            self._encoder = TextCrossEncoder(model_name=self.model, cache_dir=cache)
        return self._encoder

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        scores = [
            float(s) for s in self._load().rerank(query, passages, batch_size=self.batch_size)
        ]
        if len(scores) != len(passages):
            raise RuntimeError(f"reranker returned {len(scores)} scores for {len(passages)}")
        return scores


class RerankingRetriever:
    """Wraps a first-stage retriever and reorders its top `candidates` with a reranker.

    Returned scores are the reranker's, not the first stage's. Ties keep first-stage order.
    """

    def __init__(self, base: Retriever, reranker: Reranker, *, candidates: int = 10) -> None:
        if candidates < 1:
            raise ValueError("candidates must be at least 1")
        self.base = base
        self.reranker = reranker
        self.candidates = candidates
        self.name = f"{base.name}+rerank"

    @property
    def chunks(self) -> Sequence[Chunk]:
        return self.base.chunks

    def search(self, query: str, k: int) -> list[ScoredChunk]:
        pool = self.base.search(query, max(k, self.candidates))
        if not pool:
            return []
        with tracer.start_as_current_span("docqa.rerank") as span:
            span.set_attribute("docqa.reranker", self.reranker.name)
            span.set_attribute("docqa.candidates", len(pool))
            scores = self.reranker.score(query, [h.chunk.index_text for h in pool])
        order = sorted(range(len(pool)), key=lambda i: (-scores[i], i))[:k]
        return [ScoredChunk(chunk=pool[i].chunk, score=scores[i]) for i in order]
