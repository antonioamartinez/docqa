"""The graded-answer judge check: its data files, the agreement report and the CLI command.

No test calls an API: the judge is `FakeJudge` from the judge tests, or a scripted one here.
"""

from __future__ import annotations

import json

import pytest

from docqa.cli import main
from docqa.eval import judge as judge_module
from docqa.eval.agreement import GradedAnswer, check_agreement, load_graded, render_agreement
from docqa.eval.dataset import EvalCase, load_cases
from docqa.eval.judge import JudgeError, Label, Verdict

from .conftest import REPO_ROOT
from .test_judge import no_anthropic_auth  # noqa: F401  (pytest fixture)

GOLDEN = REPO_ROOT / "data" / "eval" / "golden.jsonl"
GRADED = REPO_ROOT / "data" / "eval" / "judge_check.jsonl"
GRADED_CLAUDE = REPO_ROOT / "data" / "eval" / "judge_check_claude.jsonl"


class ScriptedJudge:
    """Returns a fixed label per question, or raises for questions mapped to None."""

    name = "scripted"

    def __init__(self, labels: dict[str, Label | None]) -> None:
        self.labels = labels
        self.calls: list[tuple[str, str, str]] = []

    async def judge(self, question: str, answer: str, reference: str) -> Verdict:
        self.calls.append((question, answer, reference))
        label = self.labels[question]
        if label is None:
            raise JudgeError("scripted failure")
        return Verdict(label=label, reason=f"scripted {label}")


def _cases() -> list[EvalCase]:
    return [
        EvalCase(id="a", question="qa", relevant_docs=["d"], reference="ra"),
        EvalCase(id="b", question="qb", relevant_docs=["d"], reference="rb"),
        EvalCase(id="c", question="qc", relevant_docs=["d"], reference="rc"),
        EvalCase(id="d", question="qd", relevant_docs=["d"], reference="rd"),
        EvalCase(id="no-ref", question="qn", relevant_docs=["d"]),
        EvalCase(id="neg", question="qx", answerable=False),
    ]


def _graded() -> list[GradedAnswer]:
    return [
        GradedAnswer(id="a", answer="answer a", label="correct"),
        GradedAnswer(id="b", answer="answer b", label="partially_correct"),
        GradedAnswer(id="c", answer="answer c", label="incorrect"),
        GradedAnswer(id="d", answer="answer d", label="correct"),
    ]


def test_every_answerable_golden_case_has_a_reference():
    cases = load_cases(GOLDEN)
    answerable = [c for c in cases if c.answerable]
    assert len(answerable) == 30
    assert all(c.reference for c in answerable)


def test_bundled_grades_cover_every_referenced_golden_case():
    cases = load_cases(GOLDEN)
    graded = load_graded(GRADED, cases)
    assert sorted(g.id for g in graded) == sorted(c.id for c in cases if c.reference)
    assert all(g.answer.strip() and g.note for g in graded)


def test_bundled_claude_grades_cover_every_answered_golden_case():
    # Claude refused generics-builtin, so its file grades the other 29 referenced cases.
    cases = load_cases(GOLDEN)
    graded = load_graded(GRADED_CLAUDE, cases)
    referenced = {c.id for c in cases if c.reference}
    assert sorted(g.id for g in graded) == sorted(referenced - {"generics-builtin"})
    assert all(g.answer.strip() and g.note for g in graded)


@pytest.mark.parametrize(
    ("line", "match"),
    [
        ({"id": "missing", "answer": "x", "label": "correct"}, "no such case"),
        ({"id": "no-ref", "answer": "x", "label": "correct"}, "no reference answer"),
        ({"id": "neg", "answer": "x", "label": "correct"}, "no reference answer"),
    ],
)
def test_load_graded_rejects_cases_it_cannot_judge(tmp_path, line, match):
    path = tmp_path / "graded.jsonl"
    path.write_text(json.dumps(line) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        load_graded(path, _cases())


def test_load_graded_rejects_duplicates_and_unknown_labels(tmp_path):
    path = tmp_path / "graded.jsonl"
    line = json.dumps({"id": "a", "answer": "x", "label": "correct"})
    path.write_text(f"{line}\n{line}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="graded twice"):
        load_graded(path, _cases())
    path.write_text(json.dumps({"id": "a", "answer": "x", "label": "fine"}) + "\n")
    with pytest.raises(ValueError, match="label"):
        load_graded(path, _cases())


async def test_agreement_counts_exact_and_correct_or_not_matches():
    # a: agree. b: partial vs incorrect, both "not correct". c: incorrect vs correct. d: fails.
    judge = ScriptedJudge({"qa": "correct", "qb": "incorrect", "qc": "correct", "qd": None})
    report = await check_agreement(judge, _graded(), _cases())

    assert judge.calls[0] == ("qa", "answer a", "ra")
    assert (report.graded, report.judged, report.errors) == (4, 3, 1)
    assert report.exact == round(1 / 3, 4)
    assert report.correct_or_not == round(2 / 3, 4)
    assert report.graded_score == 0.5
    assert report.judge_score == round(2 / 3, 4)
    assert report.confusion["partially_correct"]["incorrect"] == 1
    assert report.confusion["incorrect"]["correct"] == 1
    assert sum(sum(row.values()) for row in report.confusion.values()) == 3
    assert [r.id for r in report.disagreements] == ["b", "c"]

    text = render_agreement(report)
    assert "| same label as the grade | 0.333 |" in text
    assert "c: graded incorrect, judge correct (scripted correct)" in text
    assert "d: scripted failure" in text


async def test_agreement_scores_keyword_recall_on_the_same_answers():
    cases = [
        EvalCase(
            id="a", question="qa", relevant_docs=["d"], reference="r", expected_keywords=["x"]
        ),
        EvalCase(
            id="b", question="qb", relevant_docs=["d"], reference="r", expected_keywords=["x"]
        ),
        EvalCase(
            id="c", question="qc", relevant_docs=["d"], reference="r", expected_keywords=["x", "y"]
        ),
        EvalCase(
            id="d", question="qd", relevant_docs=["d"], reference="r", expected_keywords=["x"]
        ),
    ]
    graded = [
        GradedAnswer(id="a", answer="has X", label="correct"),  # agree
        GradedAnswer(id="b", answer="has x", label="incorrect"),  # keywords over-credit
        GradedAnswer(id="c", answer="just x", label="correct"),  # keywords under-credit
        GradedAnswer(id="d", answer="none", label="partially_correct"),  # agree: not correct
    ]
    # The judge fails on d, so d drops out of the keyword numbers too.
    judge = ScriptedJudge({"qa": "correct", "qb": "incorrect", "qc": "correct", "qd": None})
    report = await check_agreement(judge, graded, cases)

    assert [r.keyword_recall for r in report.rows] == [1.0, 1.0, 0.5, 0.0]
    assert report.keyword_score == round(2.5 / 3, 4)
    assert report.keyword_correct_or_not == round(1 / 3, 4)
    assert [r.id for r in report.keyword_disagreements] == ["b", "c"]
    assert report.correct_or_not == 1.0

    text = render_agreement(report)
    assert "| keyword recall: same call on correct or not | 0.333 |" in text
    assert "c: graded correct, keyword recall 0.50" in text


async def test_agreement_with_every_call_failing_has_no_scores():
    judge = ScriptedJudge({"qa": None})
    report = await check_agreement(judge, _graded()[:1], _cases())
    assert (report.judged, report.errors) == (0, 1)
    assert report.exact is None
    assert report.correct_or_not is None
    assert "| same label as the grade | n/a |" in render_agreement(report)


def test_cli_judge_check_needs_a_judge(capsys):
    assert main(["judge-check"]) == 2
    assert "choose a judge" in capsys.readouterr().err


def test_cli_judge_check_rejects_a_bad_graded_file(capsys, tmp_path):
    path = tmp_path / "graded.jsonl"
    path.write_text(json.dumps({"id": "missing", "answer": "x", "label": "correct"}) + "\n")
    assert main(["judge-check", "--judge", "anthropic", "--graded", str(path)]) == 2
    assert "no such case" in capsys.readouterr().err


def test_cli_judge_check_without_credentials_stops_before_any_call(
    no_anthropic_auth,  # noqa: F811
    capsys,
):
    assert main(["judge-check", "--judge", "anthropic"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "ANTHROPIC_API_KEY" in captured.err


def test_cli_judge_check_reports_agreement_on_the_bundled_set(monkeypatch, capsys, tmp_path):
    graded = {json.loads(ln)["id"]: json.loads(ln) for ln in GRADED.read_text().splitlines()}
    questions = {c.id: c.question for c in load_cases(GOLDEN)}
    # A judge that agrees with every grade.
    fake = ScriptedJudge({questions[i]: g["label"] for i, g in graded.items()})
    monkeypatch.setattr(judge_module, "build_judge", lambda kind, **_: fake)
    out = tmp_path / "agreement.json"

    assert main(["judge-check", "--judge", "anthropic", "--json", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "30 of 30 graded answers judged, 0 failed" in printed
    assert "| same label as the grade | 1.000 |" in printed
    assert "disagreements" not in printed
    assert len(fake.calls) == 30
    assert json.loads(out.read_text(encoding="utf-8"))["exact"] == 1.0
