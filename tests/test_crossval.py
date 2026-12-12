"""Cross-validation must never score a question with a threshold fitted on that question."""

from __future__ import annotations

import json
from collections import Counter

import pytest

from docqa.cli import main
from docqa.eval import crossval
from docqa.eval.crossval import cross_validate, render_crossval, stratified_folds
from docqa.eval.dataset import EvalCase
from docqa.retrieval.rerank import RerankingRetriever
from docqa.service import QAService


class ScriptedStats:
    """Stands in for TermStats: each question gets a fixed coverage, whatever the passage."""

    def __init__(self, coverage: dict[str, float]) -> None:
        self._coverage = coverage

    def coverage(self, query: str, text: str) -> float:
        return self._coverage[query]

    def idf(self, term: str) -> float:
        return 1.0


# Questions that retrieve passages from the fixture corpus, so only coverage decides.
QUESTIONS = {
    "a-high": ("How often should I descale the kettle?", True, 0.9),
    "a-edge": ("What tire pressure do road bikes need?", True, 0.55),
    "u-low": ("How do I feed a sourdough starter?", False, 0.1),
    "u-edge": ("How do I clean a bicycle chain?", False, 0.5),
}


def _cases() -> list[EvalCase]:
    return [
        EvalCase(
            id=cid,
            question=q,
            answerable=answerable,
            relevant_docs=["kettles"] if answerable else [],
        )
        for cid, (q, answerable, _) in QUESTIONS.items()
    ]


@pytest.fixture
def scripted_service(service: QAService) -> QAService:
    service.stats = ScriptedStats({q: cov for q, _, cov in QUESTIONS.values()})
    return service


@pytest.mark.parametrize(("n", "k"), [(37, 5), (37, 10), (37, 37), (10, 3), (2, 2)])
def test_folds_partition_every_case_once(n, k):
    labels = [i % 4 != 0 for i in range(n)]
    folds = stratified_folds(labels, k, seed=0)
    assert len(folds) == k
    flat = [i for fold in folds for i in fold]
    assert sorted(flat) == list(range(n))
    sizes = [len(f) for f in folds]
    assert max(sizes) - min(sizes) <= 1
    assert all(f == sorted(f) for f in folds)


def test_folds_spread_each_class_evenly():
    labels = [True] * 30 + [False] * 7
    folds = stratified_folds(labels, 5, seed=3)
    unanswerable = [sum(not labels[i] for i in fold) for fold in folds]
    answerable = [sum(labels[i] for i in fold) for fold in folds]
    assert Counter(unanswerable) == Counter({1: 3, 2: 2})
    assert answerable == [6] * 5


def test_folds_depend_only_on_the_seed():
    labels = [True] * 30 + [False] * 7
    assert stratified_folds(labels, 5, seed=1) == stratified_folds(labels, 5, seed=1)
    assert stratified_folds(labels, 5, seed=1) != stratified_folds(labels, 5, seed=2)


@pytest.mark.parametrize("k", [0, 1, 5])
def test_folds_reject_impossible_counts(k):
    with pytest.raises(ValueError, match="fold"):
        stratified_folds([True, False, True, False], k)


async def test_held_out_scores_are_lower_than_in_sample_when_the_cut_is_tight(scripted_service):
    """With one fitted cut, all four questions separate (0.55 answers, 0.5 refuses). Leave
    either edge question out and the cut fitted on the other three misplaces it."""
    report = await cross_validate(scripted_service, _cases(), folds=4, seed=0)
    assert report.in_sample.abstention_accuracy == 1.0
    assert report.fitted_threshold == pytest.approx(0.525)
    assert report.held_out.abstention_accuracy == 0.5
    wrong = {
        r.id
        for r in report.held_out.results
        if r.abstained == r.answerable  # refused an answerable one, or answered an unanswerable
    }
    assert wrong == {"a-edge", "u-edge"}
    by_fold = {f.test_ids[0]: f.threshold for f in report.fold_results}
    assert by_fold["a-edge"] == pytest.approx(0.7)  # fitted on 0.9 against 0.1 and 0.5
    assert by_fold["u-edge"] == pytest.approx(0.325)  # fitted on 0.9 and 0.55 against 0.1


async def test_each_fold_is_fitted_without_its_own_cases(scripted_service, monkeypatch):
    seen: list[list[float]] = []
    real = crossval.choose_threshold

    def spy(scores, labels):
        seen.append(sorted(scores))
        return real(scores, labels)

    monkeypatch.setattr(crossval, "choose_threshold", spy)
    report = await cross_validate(scripted_service, _cases(), folds=2, seed=5)
    every = sorted(cov for _, _, cov in QUESTIONS.values())
    for fold, train_scores in zip(report.fold_results, seen, strict=False):
        held = sorted(QUESTIONS[cid][2] for cid in fold.test_ids)
        assert sorted(train_scores + held) == every
        assert fold.train == len(train_scores)
    assert seen[-1] == every  # the final in-sample fit uses everything


async def test_cross_validation_restores_the_threshold_and_keeps_case_order(scripted_service):
    scripted_service.abstain_threshold = 0.42
    report = await cross_validate(scripted_service, _cases(), folds=2, seed=0)
    assert scripted_service.abstain_threshold == 0.42
    assert report.configured_threshold == 0.42
    assert [r.id for r in report.held_out.results] == list(QUESTIONS)
    assert report.held_out.cases == 4
    table = render_crossval(report)
    assert "| 2-fold | per fold | held-out folds (4) |" in table
    assert "| configured | 0.420 | all 4 |" in table


async def test_cross_validation_refuses_when_the_reranker_decides(service):
    class Constant:
        name = "constant"

        def score(self, query, passages):
            return [0.0] * len(passages)

    service.retriever = RerankingRetriever(service.retriever, Constant())
    service.relevance_threshold = -0.7
    with pytest.raises(ValueError, match="reranker score decides"):
        await cross_validate(service, _cases(), folds=2)


def test_cli_crossval_on_the_fixture_corpus(monkeypatch, capsys, tmp_path, settings):
    monkeypatch.setenv("DOCQA_CORPUS_DIR", str(settings.corpus_dir))
    monkeypatch.setenv("DOCQA_CHUNK_WORDS", "40")
    monkeypatch.setenv("DOCQA_OVERLAP_WORDS", "10")
    monkeypatch.setenv("DOCQA_LSA_DIM", "8")
    cases = tmp_path / "cases.jsonl"
    cases.write_text(
        "\n".join(c.model_dump_json() for c in _cases()) + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "cv.json"
    code = main(["crossval", "--cases", str(cases), "--folds", "2", "--json", str(out)])
    assert code == 0
    printed = capsys.readouterr().out
    assert "2-fold cross-validation of DOCQA_ABSTAIN_THRESHOLD" in printed
    assert "held-out folds (4)" in printed
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert len(saved["fold_results"]) == 2
    assert len(saved["held_out"]["results"]) == 4


def test_cli_crossval_refuses_with_reranking_on(monkeypatch, capsys):
    monkeypatch.setenv("DOCQA_RERANKER", "cross-encoder")
    assert main(["crossval"]) == 1
    assert "unset DOCQA_RERANKER" in capsys.readouterr().err
