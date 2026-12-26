"""Orchestrates retrieve -> decide -> generate -> verify. Framework-free, so the API, the CLI
and the evaluation harness all exercise exactly the same code path."""

from __future__ import annotations

import re
import time
from collections.abc import Sequence

import anyio.to_thread

from docqa.answer.base import NO_ANSWER, Generator, GeneratorError, Passage
from docqa.answer.factory import build_generator
from docqa.config import Settings
from docqa.corpus import chunk_corpus, load_corpus
from docqa.models import Answer, Chunk, Citation, Document, ScoredChunk
from docqa.observability import logger, tracer
from docqa.retrieval.base import Retriever
from docqa.retrieval.factory import build_reranker, build_retriever, with_reranker
from docqa.retrieval.persist import IndexStore
from docqa.retrieval.rerank import Reranker, RerankingRetriever
from docqa.retrieval.stats import TermStats
from docqa.text import split_sentences

_MARKER_RE = re.compile(r"\[(\d+)\]")
_LEADING_MARKERS_RE = re.compile(r"^(?:\[\d+\]\s*)+")


class QAService:
    def __init__(
        self,
        *,
        documents: Sequence[Document],
        retriever: Retriever,
        generator: Generator,
        stats: TermStats,
        top_k: int = 4,
        abstain_threshold: float = 0.5,
        relevance_threshold: float | None = None,
    ) -> None:
        self.documents = list(documents)
        self.retriever = retriever
        self.generator = generator
        self.stats = stats
        self.top_k = top_k
        self.abstain_threshold = abstain_threshold
        # Used only when the retriever is a RerankingRetriever.
        self.relevance_threshold = relevance_threshold

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        generator: Generator | None = None,
        reranker: Reranker | None = None,
    ) -> QAService:
        """Build the service from settings. `reranker` overrides `settings.reranker`."""
        documents = load_corpus(settings.corpus_dir)
        chunks = chunk_corpus(
            documents, max_words=settings.chunk_words, overlap_words=settings.overlap_words
        )
        if not chunks:
            raise ValueError(f"no indexable text found in {settings.corpus_dir}")
        stats = TermStats(chunks)
        reranker = reranker or build_reranker(settings)
        retriever = with_reranker(
            build_retriever(
                settings.retriever,
                chunks,
                lsa_dim=settings.lsa_dim,
                store=IndexStore(settings.index_dir) if settings.index_dir else None,
            ),
            reranker,
            candidates=settings.rerank_candidates,
        )
        return cls(
            documents=documents,
            retriever=retriever,
            generator=generator or build_generator(settings, stats.idf),
            stats=stats,
            top_k=settings.top_k,
            abstain_threshold=settings.abstain_threshold,
            relevance_threshold=settings.rerank_threshold,
        )

    @property
    def chunks(self) -> Sequence[Chunk]:
        return self.retriever.chunks

    async def search(self, query: str, k: int) -> list[ScoredChunk]:
        with tracer.start_as_current_span("docqa.retrieve") as span:
            span.set_attribute("docqa.retriever", self.retriever.name)
            span.set_attribute("docqa.k", k)
            # Ranking is CPU-bound numpy/dict work; keep it off the event loop. The worker
            # thread inherits the span context, so a rerank span nests under this one.
            hits = await anyio.to_thread.run_sync(self.retriever.search, query, k)
            span.set_attribute("docqa.hits", len(hits))
            return hits

    async def ask(self, question: str, k: int | None = None) -> Answer:
        with tracer.start_as_current_span("docqa.ask") as span:
            try:
                answer, reason = await self._ask(question, k or self.top_k)
            except GeneratorError as exc:
                # Logged here, inside the span, so the line carries the failed trace's id.
                logger.warning(
                    "ask failed",
                    extra={
                        "retriever": self.retriever.name,
                        "generator": self.generator.name,
                        "k": k or self.top_k,
                        "error": str(exc),
                        "question_chars": len(question),
                    },
                )
                raise
            fields: dict[str, str | bool | int | float | None] = {
                "retriever": answer.retriever,
                "generator": answer.generator,
                "k": k or self.top_k,
                "abstained": answer.abstained,
                "abstain_reason": reason,
                "grounded": answer.grounded,
                "coverage": answer.coverage,
                "relevance": answer.relevance,
                "citations": len(answer.citations),
                "dropped_citations": len(answer.dropped_citations),
                "latency_ms": answer.latency_ms,
            }
            span.set_attributes({f"docqa.{k}": v for k, v in fields.items() if v is not None})
            # The question text stays out of logs and spans; it may be sensitive.
            logger.info("ask finished", extra={**fields, "question_chars": len(question)})
            return answer

    async def _ask(self, question: str, k: int) -> tuple[Answer, str | None]:
        """Run the pipeline. Returns the answer and, if it abstained, which check refused."""
        started = time.perf_counter()
        hits = await self.search(question, k)
        coverage = max(
            (self.stats.coverage(question, h.chunk.index_text) for h in hits), default=0.0
        )
        # A reranker scores the question and passage together, so its top score is a direct
        # relevance signal. Other retrievers' scores are not comparable across questions.
        relevance = (
            round(max(h.score for h in hits), 4)
            if hits and isinstance(self.retriever, RerankingRetriever)
            else None
        )

        def finish(**fields: object) -> Answer:
            elapsed = (time.perf_counter() - started) * 1000
            return Answer.model_validate(
                {
                    "question": question,
                    "coverage": round(coverage, 4),
                    "relevance": relevance,
                    "retriever": self.retriever.name,
                    "generator": self.generator.name,
                    "latency_ms": round(elapsed, 2),
                    **fields,
                }
            )

        # Abstain before calling the generator: cheaper, and no chance of a confident
        # answer built on passages that do not support the question. With a reranker and a
        # calibrated threshold, its score decides; otherwise the word-coverage check does.
        if relevance is not None and self.relevance_threshold is not None:
            supported, check = relevance >= self.relevance_threshold, "relevance"
        else:
            supported, check = coverage >= self.abstain_threshold, "coverage"
        if not hits or not supported:
            refused = finish(answer=NO_ANSWER, abstained=True, grounded=False, citations=[])
            return refused, "no_hits" if not hits else check

        passages = [Passage(number=i, chunk=h.chunk) for i, h in enumerate(hits, start=1)]
        with tracer.start_as_current_span("docqa.generate") as span:
            span.set_attribute("docqa.generator", self.generator.name)
            span.set_attribute("docqa.passages", len(passages))
            draft = await self.generator.generate(question, passages)
            span.set_attribute("docqa.abstained", draft.abstained)
        if draft.abstained:
            refused = finish(answer=NO_ANSWER, abstained=True, grounded=False, citations=[])
            return refused, "generator"

        citations, dropped = _resolve_citations(draft.text, passages)
        answer = finish(
            answer=draft.text,
            abstained=False,
            # A cut-off answer is incomplete, however well its surviving sentences are cited.
            grounded=bool(citations)
            and not dropped
            and not draft.truncated
            and _every_sentence_cited(draft.text),
            truncated=draft.truncated,
            citations=citations,
            dropped_citations=dropped,
        )
        return answer, None


def _every_sentence_cited(text: str) -> bool:
    """One cited sentence must not vouch for the uncited ones around it.

    Markers may sit before or after a sentence's full stop ("... level [2]." or "... level.
    [2]"), so markers at the start of a piece belong to the sentence before it.
    """
    cited: list[bool] = []
    for piece in split_sentences(text):
        lead = _LEADING_MARKERS_RE.match(piece)
        if lead and cited:
            cited[-1] = True
            piece = piece[lead.end() :].strip()
        if piece:
            cited.append(bool(_MARKER_RE.search(piece)))
    return bool(cited) and all(cited)


def _resolve_citations(text: str, passages: Sequence[Passage]) -> tuple[list[Citation], list[int]]:
    """Map [n] markers back to chunks. Markers with no matching passage are reported."""
    by_number = {p.number: p.chunk for p in passages}
    citations: list[Citation] = []
    dropped: list[int] = []
    seen: set[int] = set()
    for match in _MARKER_RE.finditer(text):
        n = int(match.group(1))
        if n in seen:
            continue
        seen.add(n)
        chunk = by_number.get(n)
        if chunk is None:
            dropped.append(n)
            continue
        citations.append(
            Citation(
                marker=n,
                chunk_id=chunk.id,
                doc_id=chunk.doc_id,
                title=chunk.title,
                section=chunk.section,
            )
        )
    return citations, dropped
