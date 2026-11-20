"""Hybrid retrieval with reciprocal rank fusion (RRF).

RRF combines ranked lists using only ranks: score(d) = sum(1 / (k + rank_i(d))).
Using ranks sidesteps the fact that BM25 scores are unbounded while cosine similarities
sit in [-1, 1], so no per-corpus score calibration is needed.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from docqa.models import Chunk, ScoredChunk
from docqa.retrieval.base import Retriever


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[ScoredChunk]], *, k: int = 60
) -> list[ScoredChunk]:
    fused: dict[str, float] = defaultdict(float)
    by_id: dict[str, Chunk] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            fused[hit.chunk.id] += 1.0 / (k + rank)
            by_id[hit.chunk.id] = hit.chunk
    ordered = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))
    return [ScoredChunk(chunk=by_id[cid], score=score) for cid, score in ordered]


class HybridRetriever:
    name = "hybrid"

    def __init__(self, retrievers: Sequence[Retriever], *, candidates: int = 50, rrf_k: int = 60):
        if not retrievers:
            raise ValueError("HybridRetriever needs at least one retriever")
        self.retrievers = list(retrievers)
        self.candidates = candidates
        self.rrf_k = rrf_k

    @property
    def chunks(self) -> Sequence[Chunk]:
        return self.retrievers[0].chunks

    def search(self, query: str, k: int) -> list[ScoredChunk]:
        rankings = [r.search(query, self.candidates) for r in self.retrievers]
        return reciprocal_rank_fusion(rankings, k=self.rrf_k)[:k]
