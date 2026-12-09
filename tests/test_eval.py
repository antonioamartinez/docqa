import json

import pytest
from pydantic import ValidationError

from docqa.cli import main
from docqa.config import Settings
from docqa.corpus import chunk_corpus, load_corpus
from docqa.eval import metrics as m
from docqa.eval.dataset import EvalCase, Thresholds, load_cases
from docqa.eval.runner import render_table, run_eval
from docqa.service import QAService
from tests.conftest import REPO_ROOT


def test_recall_and_reciprocal_rank():
    ranked = ["a", "b", "c"]
    assert m.recall_at_k(ranked, {"b"}, 1) == 0.0
    assert m.recall_at_k(ranked, {"b"}, 2) == 1.0
    assert m.reciprocal_rank(ranked, {"c"}) == pytest.approx(1 / 3)
    assert m.reciprocal_rank(ranked, {"z"}) == 0.0


def test_keyword_recall_is_case_insensitive():
    assert m.keyword_recall("Use 4 Spaces.", ["4 spaces", "tabs"]) == 0.5
    assert m.keyword_recall("anything", []) == 1.0


def test_percentile_nearest_rank():
    assert m.percentile([5, 1, 3, 2, 4], 50) == 3
    assert m.percentile([5, 1, 3, 2, 4], 95) == 5
    assert m.percentile([], 50) == 0.0


def test_dataset_rejects_inconsistent_cases():
    with pytest.raises(ValidationError):
        EvalCase(id="x", question="q", answerable=True)
    with pytest.raises(ValidationError):
        EvalCase(id="y", question="q", answerable=False, relevant_docs=["a"])


def test_dataset_rejects_duplicate_ids(tmp_path):
    line = json.dumps({"id": "dup", "question": "q", "answerable": False})
    path = tmp_path / "cases.jsonl"
    path.write_text(f"{line}\n{line}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_cases(path)


async def test_runner_scores_fixture_corpus(settings):
    service = QAService.from_settings(settings)  # real extractive generator
    cases = [
        EvalCase(
            id="k",
            question="How often should I descale the kettle?",
            relevant_docs=["kettles"],
            expected_keywords=["monthly"],
        ),
        EvalCase(id="z", question="What is the airspeed of a zeppelin?", answerable=False),
    ]
    report = await run_eval(service, cases)
    assert report.recall_at_1 == 1.0
    assert report.keyword_recall == 1.0
    assert report.abstention_accuracy == 1.0
    assert report.failures(Thresholds(recall_at_k=0.9)) == []
    assert report.failures(Thresholds(mrr=1.1)) == ["mrr: 1.000 < required 1.100"]
    assert "| hybrid | extractive |" in render_table([report])


def test_bundled_golden_set_loads():
    cases = load_cases(REPO_ROOT / "data" / "eval" / "golden.jsonl")
    assert len(cases) >= 30
    assert any(not c.answerable for c in cases)


def test_bundled_hard_set_loads():
    cases = load_cases(REPO_ROOT / "data" / "eval" / "hard.jsonl")
    golden = load_cases(REPO_ROOT / "data" / "eval" / "golden.jsonl")
    assert len(cases) >= 25
    assert any(not c.answerable for c in cases)
    assert not {c.id for c in cases} & {c.id for c in golden}


EVAL_DIR = REPO_ROOT / "data" / "eval"
EVAL_SETS = ("golden", "hard", "calibration", "heldout")


def test_bundled_heldout_set_is_disjoint_from_the_other_sets():
    """The held-out set only means something if no question in it was seen while tuning."""
    heldout = load_cases(EVAL_DIR / "heldout.jsonl")
    assert len(heldout) >= 30
    assert any(not c.answerable for c in heldout)
    for name in ("golden", "hard", "calibration"):
        other = load_cases(EVAL_DIR / f"{name}.jsonl")
        assert not {c.id for c in heldout} & {c.id for c in other}, name
        questions = {c.question.lower() for c in other}
        assert not {c.question.lower() for c in heldout} & questions, name


@pytest.mark.parametrize("name", EVAL_SETS)
def test_expected_keywords_occur_in_a_relevant_document(name):
    """A keyword no relevant chunk contains can never be matched, so it would be a label error."""
    chunks = chunk_corpus(load_corpus(REPO_ROOT / "data" / "corpus"))
    doc_ids = {c.doc_id for c in chunks}
    for case in load_cases(EVAL_DIR / f"{name}.jsonl"):
        assert set(case.relevant_docs) <= doc_ids, case.id
        texts = [c.text.lower() for c in chunks if c.doc_id in case.relevant_docs]
        for keyword in case.expected_keywords:
            assert any(keyword.lower() in t for t in texts), f"{case.id}: {keyword}"


def test_cli_gate_passes_on_bundled_corpus(monkeypatch, capsys):
    """The same gate CI runs, executed as a test so a regression fails locally too."""
    monkeypatch.chdir(REPO_ROOT)
    assert Settings().corpus_dir.exists()
    assert main(["eval", "--retriever", "hybrid", "--gate"]) == 0
    assert "gate passed" in capsys.readouterr().out
