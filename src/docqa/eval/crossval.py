"""k-fold cross-validation of the word-coverage answer threshold.

`DOCQA_ABSTAIN_THRESHOLD` decides whether the service answers when reranking is off. Fitting it
on a question set and then scoring the same set reports how well the threshold fits those
questions, not how it does on new ones. Here each fold's threshold is fitted on the other
folds with the same rule `docqa calibrate` uses (`choose_threshold`), and the questions in the
fold are then answered by the real service with that threshold. Pooling the folds gives one
report in which no question was scored by a threshold fitted on it.

This covers the threshold only. The design choices made while reading failures on a set (the
sentence filters, the floors in thresholds.json) are not refitted per fold, so they still
flatter that set.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

from pydantic import BaseModel

from docqa.eval.calibrate import accuracy_at, choose_threshold
from docqa.eval.dataset import EvalCase
from docqa.eval.runner import CaseResult, EvalReport, run_eval, summarize
from docqa.retrieval.rerank import RerankingRetriever
from docqa.service import QAService


def stratified_folds(labels: Sequence[bool], k: int, *, seed: int = 0) -> list[list[int]]:
    """Split case indices into `k` folds with answerable and unanswerable cases spread evenly.

    Each class is shuffled with `seed` and dealt round-robin, continuing from the fold where
    the previous class stopped, so fold sizes differ by at most one and every fold gets its
    share of the rarer class. Folds are disjoint, cover every index, and are sorted.
    """
    if k < 2:
        raise ValueError("cross-validation needs at least 2 folds")
    if k > len(labels):
        raise ValueError(f"cannot make {k} folds from {len(labels)} cases")
    rng = random.Random(seed)
    folds: list[list[int]] = [[] for _ in range(k)]
    dealt = 0
    for value in (True, False):
        members = [i for i, label in enumerate(labels) if label is value]
        rng.shuffle(members)
        for i in members:
            folds[dealt % k].append(i)
            dealt += 1
    return [sorted(fold) for fold in folds]


class FoldResult(BaseModel):
    fold: int
    train: int
    test: int
    threshold: float
    train_accuracy: float
    test_abstention_accuracy: float
    test_ids: list[str]


class CrossValReport(BaseModel):
    folds: int
    seed: int
    configured_threshold: float
    fitted_threshold: float
    fold_results: list[FoldResult]
    # The threshold the service is configured with, scored on every case.
    configured: EvalReport
    # Fitted on every case and scored on the same cases: the optimistic number.
    in_sample: EvalReport
    # Each case scored with the threshold fitted on the other folds.
    held_out: EvalReport


async def cross_validate(
    service: QAService, cases: Sequence[EvalCase], *, folds: int = 5, seed: int = 0
) -> CrossValReport:
    """Cross-validate `service.abstain_threshold` on `cases`. Restores it before returning."""
    if (
        isinstance(service.retriever, RerankingRetriever)
        and service.relevance_threshold is not None
    ):
        raise ValueError(
            "with reranking and a rerank threshold the reranker score decides, not coverage"
        )
    labels = [c.answerable for c in cases]
    split = stratified_folds(labels, folds, seed=seed)
    original = service.abstain_threshold
    try:
        configured = await run_eval(service, cases)
        # Every question's coverage, measured once. The check compares coverage to the
        # threshold and nothing else, so the threshold does not change these values.
        coverages = [r.coverage for r in configured.results]

        by_index: dict[int, CaseResult] = {}
        fold_results: list[FoldResult] = []
        for n, test in enumerate(split, start=1):
            held = set(test)
            train = [i for i in range(len(cases)) if i not in held]
            train_scores = [coverages[i] for i in train]
            train_labels = [labels[i] for i in train]
            cut = choose_threshold(train_scores, train_labels)
            service.abstain_threshold = cut.value
            report = await run_eval(service, [cases[i] for i in test])
            by_index.update(zip(test, report.results, strict=True))
            fold_results.append(
                FoldResult(
                    fold=n,
                    train=len(train),
                    test=len(test),
                    threshold=cut.value,
                    train_accuracy=accuracy_at(cut.value, train_scores, train_labels),
                    test_abstention_accuracy=report.abstention_accuracy,
                    test_ids=[cases[i].id for i in test],
                )
            )
        held_out = summarize(
            [by_index[i] for i in range(len(cases))],
            retriever=configured.retriever,
            generator=configured.generator,
            k=configured.k,
        )

        fitted = choose_threshold(coverages, labels)
        service.abstain_threshold = fitted.value
        in_sample = await run_eval(service, cases)
    finally:
        service.abstain_threshold = original

    return CrossValReport(
        folds=folds,
        seed=seed,
        configured_threshold=original,
        fitted_threshold=fitted.value,
        fold_results=fold_results,
        configured=configured,
        in_sample=in_sample,
        held_out=held_out,
    )


def render_crossval(report: CrossValReport) -> str:
    fold_rows = [
        "| fold | train | test | fitted threshold | train accuracy | test abstention accuracy |",
        "|---|---|---|---|---|---|",
        *(
            f"| {f.fold} | {f.train} | {f.test} | {f.threshold:.3f} | {f.train_accuracy:.3f} "
            f"| {f.test_abstention_accuracy:.3f} |"
            for f in report.fold_results
        ),
    ]
    n = report.configured.cases
    rows = [
        ("configured", f"{report.configured_threshold:.3f}", f"all {n}", report.configured),
        ("fitted on all", f"{report.fitted_threshold:.3f}", f"the same {n}", report.in_sample),
        (
            f"{report.folds}-fold",
            "per fold",
            f"held-out folds ({n})",
            report.held_out,
        ),
    ]
    summary = [
        "| threshold | value | scored on | keyword recall | citation precision "
        "| abstention accuracy | refused answerable | refused unanswerable |",
        "|---|---|---|---|---|---|---|---|",
        *(
            f"| {name} | {value} | {scored} | {r.keyword_recall:.3f} | {r.citation_precision:.3f}"
            f" | {r.abstention_accuracy:.3f} | {_count(r, True)} | {_count(r, False)} |"
            for name, value, scored, r in rows
        ),
    ]
    return "\n".join([*fold_rows, "", *summary])


def _count(report: EvalReport, answerable: bool) -> str:
    group = [r for r in report.results if r.answerable is answerable]
    return f"{sum(r.abstained for r in group)} of {len(group)}"
