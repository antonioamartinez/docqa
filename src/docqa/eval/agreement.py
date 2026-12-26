"""Check an LLM judge against graded answers.

A judge's score means something only if it agrees with a careful reading of the same answers.
`data/eval/judge_check.jsonl` freezes 30 answers the extractive generator gave to the golden
set's answerable questions, each graded against the case's reference answer with the
judge's three labels. The answers are stored, not regenerated, so the grades stay valid
when the service changes.

`check_agreement` asks a judge to grade those same answers and reports how often it gives the
graded label, how often it agrees on the coarser correct-or-not split, and every disagreement.
It scores keyword recall on the same answers too, counting an answer as correct when it has
every expected keyword, so the two can be compared on the same split. Each graded answer is
one judge call, so with a paid judge this is a paid run; keyword recall costs nothing.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, TypeAdapter

from docqa.eval.dataset import EvalCase
from docqa.eval.judge import SCORES, Judge, JudgeError, Label
from docqa.eval.metrics import keyword_recall


class GradedAnswer(BaseModel):
    id: str
    answer: str
    label: Label
    note: str = ""


class AgreementRow(BaseModel):
    id: str
    grade: Label
    judge: Label | None
    reason: str
    keyword_recall: float

    @property
    def keywords_say_correct(self) -> bool:
        # A case with no expected keywords has recall 1.0, so it counts as correct here.
        return self.keyword_recall == 1.0


class AgreementReport(BaseModel):
    judge: str
    graded: int
    judged: int
    errors: int
    exact: float | None
    correct_or_not: float | None
    graded_score: float | None
    judge_score: float | None
    # Keyword recall on the same answers, over the cases the judge graded, so both columns
    # share a denominator.
    keyword_score: float | None
    keyword_correct_or_not: float | None
    # counts[grade][judge], over cases the judge graded
    confusion: dict[str, dict[str, int]]
    rows: list[AgreementRow]

    @property
    def disagreements(self) -> list[AgreementRow]:
        return [r for r in self.rows if r.judge is not None and r.judge != r.grade]

    @property
    def keyword_disagreements(self) -> list[AgreementRow]:
        return [
            r
            for r in self.rows
            if r.judge is not None and r.keywords_say_correct != (r.grade == "correct")
        ]


_GRADED = TypeAdapter(list[GradedAnswer])


def load_graded(path: Path, cases: Sequence[EvalCase]) -> list[GradedAnswer]:
    """Load graded answers and check each one points at a case with a reference answer."""
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    graded = _GRADED.validate_json("[" + ",".join(lines) + "]")
    by_id = {c.id: c for c in cases}
    seen: set[str] = set()
    for g in graded:
        if g.id in seen:
            raise ValueError(f"{g.id}: graded twice")
        seen.add(g.id)
        case = by_id.get(g.id)
        if case is None:
            raise ValueError(f"{g.id}: no such case in the evaluation set")
        if case.reference is None:
            raise ValueError(f"{g.id}: the case has no reference answer to grade against")
    return graded


def _mean(values: Sequence[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


async def check_agreement(
    judge: Judge, graded: Sequence[GradedAnswer], cases: Sequence[EvalCase]
) -> AgreementReport:
    by_id = {c.id: c for c in cases}
    rows: list[AgreementRow] = []
    # Sequential, as in the runner: no burst of parallel requests to a paid API.
    for g in graded:
        case = by_id[g.id]
        assert case.reference is not None  # checked by load_graded
        recall = keyword_recall(g.answer, case.expected_keywords)
        try:
            verdict = await judge.judge(case.question, g.answer, case.reference)
        except JudgeError as exc:
            rows.append(
                AgreementRow(
                    id=g.id, grade=g.label, judge=None, reason=str(exc), keyword_recall=recall
                )
            )
            continue
        rows.append(
            AgreementRow(
                id=g.id,
                grade=g.label,
                judge=verdict.label,
                reason=verdict.reason,
                keyword_recall=recall,
            )
        )

    judged = [r for r in rows if r.judge is not None]
    confusion = {h: {j: 0 for j in SCORES} for h in SCORES}
    for r in judged:
        assert r.judge is not None
        confusion[r.grade][r.judge] += 1
    exact = [float(r.judge == r.grade) for r in judged]
    coarse = [float((r.judge == "correct") == (r.grade == "correct")) for r in judged]
    return AgreementReport(
        judge=judge.name,
        graded=len(rows),
        judged=len(judged),
        errors=len(rows) - len(judged),
        exact=_mean(exact),
        correct_or_not=_mean(coarse),
        graded_score=_mean([SCORES[r.grade] for r in judged]),
        judge_score=_mean([SCORES[r.judge] for r in judged if r.judge is not None]),
        keyword_score=_mean([r.keyword_recall for r in judged]),
        keyword_correct_or_not=_mean(
            [float(r.keywords_say_correct == (r.grade == "correct")) for r in judged]
        ),
        confusion=confusion,
        rows=rows,
    )


def render_agreement(report: AgreementReport) -> str:
    def pct(x: float | None) -> str:
        return "n/a" if x is None else f"{x:.3f}"

    lines = [
        f"judge {report.judge}: {report.judged} of {report.graded} graded answers judged, "
        f"{report.errors} failed",
        "",
        "| measure | value |",
        "|---|---|",
        f"| same label as the grade | {pct(report.exact)} |",
        f"| same call on correct or not | {pct(report.correct_or_not)} |",
        f"| mean graded score | {pct(report.graded_score)} |",
        f"| mean judge score | {pct(report.judge_score)} |",
        f"| keyword recall: same call on correct or not | {pct(report.keyword_correct_or_not)} |",
        f"| mean keyword recall | {pct(report.keyword_score)} |",
        "",
        "| grade \\ judge | " + " | ".join(SCORES) + " |",
        "|---" * (len(SCORES) + 1) + "|",
    ]
    for grade, counts in report.confusion.items():
        lines.append(f"| {grade} | " + " | ".join(str(counts[j]) for j in SCORES) + " |")
    if report.disagreements:
        lines += ["", "disagreements:"]
        lines += [
            f"  {r.id}: graded {r.grade}, judge {r.judge} ({r.reason})"
            for r in report.disagreements
        ]
    if report.keyword_disagreements:
        lines += ["", "keyword recall differs from the grade (all keywords = correct):"]
        lines += [
            f"  {r.id}: graded {r.grade}, keyword recall {r.keyword_recall:.2f}"
            for r in report.keyword_disagreements
        ]
    failed = [r for r in report.rows if r.judge is None]
    if failed:
        lines += ["", "judge failures:"]
        lines += [f"  {r.id}: {r.reason}" for r in failed]
    return "\n".join(lines)
