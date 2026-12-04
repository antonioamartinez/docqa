"""Choose the reranker score above which the service answers.

The threshold is fitted on its own question set (data/eval/calibration.jsonl), never on the
sets the README reports, so reported abstention numbers are not tuned to themselves.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise

from pydantic import BaseModel

from docqa.eval.dataset import EvalCase
from docqa.retrieval.rerank import RerankingRetriever
from docqa.service import QAService


class CalibrationPoint(BaseModel):
    id: str
    answerable: bool
    relevance: float
    coverage: float


class Threshold(BaseModel):
    value: float
    accuracy: float


def accuracy_at(cut: float, scores: Sequence[float], answerable: Sequence[bool]) -> float:
    """Share of cases the cut gets right, answering when score >= cut."""
    right = sum((s >= cut) == a for s, a in zip(scores, answerable, strict=True))
    return round(right / len(scores), 4)


def choose_threshold(scores: Sequence[float], answerable: Sequence[bool]) -> Threshold:
    """The cut that best separates answerable from unanswerable (answer when score >= cut).

    Every cut is a midpoint between neighbouring distinct scores, or just outside the range.
    Among equally accurate cuts, the one in the widest gap wins: it is the least sensitive
    to a small shift in scores.
    """
    if len(scores) != len(answerable) or not scores:
        raise ValueError("need one label per score and at least one score")
    distinct = sorted(set(scores))
    # (cut, width of the gap it sits in); the two outer cuts lose ties to inner ones.
    cuts = [(distinct[0] - 1.0, 0.0)]
    cuts += [((a + b) / 2, b - a) for a, b in pairwise(distinct)]
    cuts.append((distinct[-1] + 1.0, 0.0))

    best = max(cuts, key=lambda c: (accuracy_at(c[0], scores, answerable), c[1]))
    return Threshold(value=round(best[0], 3), accuracy=accuracy_at(best[0], scores, answerable))


async def collect(service: QAService, cases: Sequence[EvalCase]) -> list[CalibrationPoint]:
    """Score each case's best retrieved passage. The service must have a reranker.

    A question that retrieves nothing abstains whatever the threshold, so it is left out.
    """
    if not isinstance(service.retriever, RerankingRetriever):
        raise ValueError("calibration needs reranking turned on")
    points: list[CalibrationPoint] = []
    for case in cases:
        answer = await service.ask(case.question)
        if answer.relevance is None:
            continue
        points.append(
            CalibrationPoint(
                id=case.id,
                answerable=case.answerable,
                relevance=answer.relevance,
                coverage=answer.coverage,
            )
        )
    return points
