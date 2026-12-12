"""Runs the golden set through the real service and aggregates retrieval and answer metrics."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel

from docqa.eval import metrics as m
from docqa.eval.dataset import EvalCase, Thresholds
from docqa.eval.judge import Judge, JudgeError, JudgeSummary
from docqa.service import QAService

RANK_DEPTH = 10


class CaseResult(BaseModel):
    id: str
    answerable: bool
    ranked_docs: list[str]
    recall_at_1: float
    recall_at_k: float
    reciprocal_rank: float
    abstained: bool
    keyword_recall: float
    citations: list[str]
    relevant_citations: int
    grounded: bool
    coverage: float
    relevance: float | None
    latency_ms: float
    answer: str
    # Set only when a judge ran and the case has a reference answer.
    judge_label: str | None = None
    judge_score: float | None = None
    judge_reason: str | None = None


class EvalReport(BaseModel):
    retriever: str
    generator: str
    k: int
    cases: int
    answerable: int
    unanswerable: int
    recall_at_1: float
    recall_at_k: float
    mrr: float
    keyword_recall: float
    citation_precision: float
    grounded_rate: float
    false_abstention_rate: float
    correct_abstention_rate: float
    abstention_accuracy: float
    latency_p50_ms: float
    latency_p95_ms: float
    results: list[CaseResult]
    judge: JudgeSummary | None = None

    def failures(self, thresholds: Thresholds) -> list[str]:
        out: list[str] = []
        for name, minimum in thresholds.model_dump(exclude_none=True).items():
            actual = float(getattr(self, name))
            if actual < minimum:
                out.append(f"{name}: {actual:.3f} < required {minimum:.3f}")
        return out


async def judge_case(
    judge: Judge, case: EvalCase, answer: str, abstained: bool
) -> dict[str, str | float | None]:
    """The judge's fields for one case. Refusing an answerable question scores 0 without a
    judge call, as it does for keyword recall."""
    if case.reference is None:
        return {}
    if abstained:
        return {"judge_label": "incorrect", "judge_score": 0.0, "judge_reason": "abstained"}
    try:
        verdict = await judge.judge(case.question, answer, case.reference)
    except JudgeError as exc:
        return {"judge_reason": f"judge failed: {exc}"}
    return {
        "judge_label": verdict.label,
        "judge_score": verdict.score,
        "judge_reason": verdict.reason,
    }


async def run_case(
    service: QAService, case: EvalCase, k: int, judge: Judge | None = None
) -> CaseResult:
    hits = await service.search(case.question, RANK_DEPTH)
    ranked = m.dedupe(h.chunk.doc_id for h in hits)
    answer = await service.ask(case.question, k)
    cited = [c.doc_id for c in answer.citations]
    relevant = set(case.relevant_docs)
    verdict = (
        await judge_case(judge, case, answer.answer, answer.abstained)
        if judge is not None and case.answerable
        else {}
    )
    return CaseResult(
        id=case.id,
        answerable=case.answerable,
        ranked_docs=ranked,
        recall_at_1=m.recall_at_k(ranked, relevant, 1),
        recall_at_k=m.recall_at_k(ranked, relevant, k),
        reciprocal_rank=m.reciprocal_rank(ranked, relevant),
        abstained=answer.abstained,
        keyword_recall=0.0
        if answer.abstained
        else m.keyword_recall(answer.answer, case.expected_keywords),
        citations=cited,
        relevant_citations=sum(d in relevant for d in cited),
        grounded=answer.grounded,
        coverage=answer.coverage,
        relevance=answer.relevance,
        latency_ms=answer.latency_ms,
        answer=answer.answer,
        **verdict,
    )


async def run_eval(
    service: QAService,
    cases: Sequence[EvalCase],
    *,
    k: int | None = None,
    judge: Judge | None = None,
) -> EvalReport:
    """Score `cases`. With a `judge`, also grade answers to cases that have a reference."""
    k = k or service.top_k
    # Sequential on purpose: latency numbers stay comparable and a remote provider is not
    # hit with a burst of parallel requests.
    results = [await run_case(service, case, k, judge) for case in cases]
    summary = None
    if judge is not None:
        with_reference = {c.id for c in cases if c.reference is not None}
        referenced = [r for r in results if r.answerable and r.id in with_reference]
        scored = [r.judge_score for r in referenced if r.judge_score is not None]
        summary = JudgeSummary(
            judge=judge.name,
            judged=len(scored),
            errors=len(referenced) - len(scored),
            score=round(m.mean(scored), 4) if scored else None,
        )
    return summarize(
        results,
        retriever=service.retriever.name,
        generator=service.generator.name,
        k=k,
        judge=summary,
    )


def summarize(
    results: Sequence[CaseResult],
    *,
    retriever: str,
    generator: str,
    k: int,
    judge: JudgeSummary | None = None,
) -> EvalReport:
    """Aggregate per-case results into a report. Cross-validation pools folds through this."""
    ans = [r for r in results if r.answerable]
    unans = [r for r in results if not r.answerable]
    answered = [r for r in ans if not r.abstained]
    total_citations = sum(len(r.citations) for r in answered)
    relevant_citations = sum(r.relevant_citations for r in answered)
    correct_decisions = sum(not r.abstained for r in ans) + sum(r.abstained for r in unans)
    latencies = [r.latency_ms for r in results]

    def r4(x: float) -> float:
        return round(x, 4)

    return EvalReport(
        retriever=retriever,
        generator=generator,
        k=k,
        cases=len(results),
        answerable=len(ans),
        unanswerable=len(unans),
        recall_at_1=r4(m.mean([r.recall_at_1 for r in ans])),
        recall_at_k=r4(m.mean([r.recall_at_k for r in ans])),
        mrr=r4(m.mean([r.reciprocal_rank for r in ans])),
        # Abstaining on an answerable question scores 0 here, so this also punishes timidity.
        keyword_recall=r4(m.mean([r.keyword_recall for r in ans])),
        citation_precision=r4(m.precision(relevant_citations, total_citations)),
        grounded_rate=r4(m.mean([float(r.grounded) for r in answered])),
        false_abstention_rate=r4(m.mean([float(r.abstained) for r in ans])),
        correct_abstention_rate=r4(m.mean([float(r.abstained) for r in unans])),
        abstention_accuracy=r4(m.precision(correct_decisions, len(results))),
        latency_p50_ms=r4(m.percentile(latencies, 50)),
        latency_p95_ms=r4(m.percentile(latencies, 95)),
        results=list(results),
        judge=judge,
    )


SUMMARY_COLUMNS: tuple[tuple[str, str], ...] = (
    ("retriever", "retriever"),
    ("generator", "generator"),
    ("recall_at_1", "R@1"),
    ("recall_at_k", "R@k"),
    ("mrr", "MRR"),
    ("keyword_recall", "keywords"),
    ("citation_precision", "cite prec"),
    ("abstention_accuracy", "abstain acc"),
    ("false_abstention_rate", "refused answerable"),
    ("correct_abstention_rate", "refused unanswerable"),
    ("latency_p50_ms", "p50 ms"),
)


def render_table(reports: Sequence[EvalReport]) -> str:
    header = "| " + " | ".join(label for _, label in SUMMARY_COLUMNS) + " |"
    rule = "|" + "|".join("---" for _ in SUMMARY_COLUMNS) + "|"
    rows = []
    for rep in reports:
        cells = []
        for field, _ in SUMMARY_COLUMNS:
            value = getattr(rep, field)
            cells.append(f"{value:.3f}" if isinstance(value, float) else str(value))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, rule, *rows])
