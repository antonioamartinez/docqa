from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field, TypeAdapter, model_validator


class EvalCase(BaseModel):
    id: str
    question: str
    answerable: bool = True
    relevant_docs: list[str] = Field(default_factory=list)
    expected_keywords: list[str] = Field(default_factory=list)
    # A correct answer written by a person, for an LLM judge to grade against. Optional: cases
    # without one are scored by keywords only.
    reference: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> EvalCase:
        if self.answerable and not self.relevant_docs:
            raise ValueError(f"{self.id}: answerable cases need relevant_docs")
        if not self.answerable and self.relevant_docs:
            raise ValueError(f"{self.id}: unanswerable cases must not list relevant_docs")
        if not self.answerable and self.reference is not None:
            raise ValueError(f"{self.id}: unanswerable cases must not have a reference answer")
        if self.reference is not None and not self.reference.strip():
            raise ValueError(f"{self.id}: reference answer is empty")
        return self


class Thresholds(BaseModel):
    """Minimum scores the CI gate enforces. Missing fields are not gated."""

    recall_at_k: float | None = None
    mrr: float | None = None
    keyword_recall: float | None = None
    citation_precision: float | None = None
    abstention_accuracy: float | None = None


_CASES = TypeAdapter(list[EvalCase])


def load_cases(path: Path) -> list[EvalCase]:
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    cases = _CASES.validate_json("[" + ",".join(lines) + "]")
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate case ids in evaluation set")
    return cases


def load_thresholds(path: Path) -> Thresholds:
    return Thresholds.model_validate_json(path.read_text(encoding="utf-8"))
