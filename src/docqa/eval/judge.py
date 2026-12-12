"""Grade answers against a reference answer with a judge, typically an LLM.

Keyword recall misses correct answers worded differently from the expected keyword ("assigning
to fields will generate an exception" against `FrozenInstanceError`). A judge reads the
question, a reference answer a person wrote, and the service's answer, and says whether the
answer states the same facts.

`Judge` is a one-method protocol, like the generators. `AnthropicJudge` asks Claude through the
official SDK (the `anthropic` extra) and returns a structured verdict. Each call is a paid API
request, so nothing in the default evaluation uses it: `docqa eval` runs a judge only when asked
(`--judge anthropic`), and even then only on cases that carry a `reference` answer. Tests use a
fake judge and a fake SDK client.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Literal, Protocol

from pydantic import BaseModel, Field, ValidationError

if TYPE_CHECKING:
    from anthropic import AsyncAnthropic

DEFAULT_JUDGE_MODEL = "claude-sonnet-5-5"

Label = Literal["correct", "partially_correct", "incorrect"]
SCORES: dict[Label, float] = {"correct": 1.0, "partially_correct": 0.5, "incorrect": 0.0}


class JudgeError(RuntimeError):
    """The judge could not produce a verdict (provider error, refusal, unparseable output)."""


class Verdict(BaseModel):
    label: Label
    reason: str = ""

    @property
    def score(self) -> float:
        return SCORES[self.label]


class Judge(Protocol):
    name: str

    async def judge(self, question: str, answer: str, reference: str) -> Verdict: ...


JUDGE_SYSTEM_PROMPT = """You grade answers from a question answering system that answers \
from technical documentation. You get the question, a reference answer written by a person, \
and the system's answer.

Grade only whether the system's answer gives the facts the reference gives:
- correct: it states the reference's key facts, in any wording, and contradicts none of them.
  Extra detail is fine if it does not contradict the reference.
- partially_correct: it states some of the reference's key facts but misses others, or adds a
  claim that contradicts a minor point.
- incorrect: it misses the key fact, contradicts the reference, or declines to answer.

Ignore citation markers such as [1] and ignore style. In reason, say in one sentence which \
fact decided the grade."""

VERDICT_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "label": {"type": "string", "enum": list(SCORES)},
        "reason": {"type": "string"},
    },
    "required": ["label", "reason"],
    "additionalProperties": False,
}


def build_judge_prompt(question: str, answer: str, reference: str) -> str:
    return (
        f"<question>\n{question}\n</question>\n\n"
        f"<reference_answer>\n{reference}\n</reference_answer>\n\n"
        f"<system_answer>\n{answer}\n</system_answer>"
    )


class AnthropicJudge:
    """A judge backed by Claude. Credentials come from the environment, as for the generator."""

    name = "anthropic"

    def __init__(
        self,
        *,
        model: str = DEFAULT_JUDGE_MODEL,
        max_tokens: int = 4096,
        timeout_s: float = 60.0,
        client: AsyncAnthropic | None = None,
    ) -> None:
        if client is None:
            try:
                import anthropic
            except ImportError as exc:  # pragma: no cover - exercised only without the extra
                raise JudgeError(
                    "the anthropic judge needs the extra: pip install 'docqa[anthropic]'"
                ) from exc
            try:
                client = anthropic.AsyncAnthropic(timeout=timeout_s)
            except anthropic.AnthropicError as exc:
                raise JudgeError(f"the anthropic judge could not load credentials: {exc}") from exc
            # Without credentials the SDK raises TypeError on the first request, which would
            # end the evaluation part way through. Check here, before any case runs.
            if not (client.api_key or client.auth_token or client.credentials is not None):
                raise JudgeError(
                    "the anthropic judge needs credentials: set ANTHROPIC_API_KEY "
                    "(or ANTHROPIC_AUTH_TOKEN), or run without --judge anthropic"
                )
        self._client = client
        self.model = model
        self.max_tokens = max_tokens

    async def judge(self, question: str, answer: str, reference: str) -> Verdict:
        import anthropic

        try:
            response = await self._client.beta.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=JUDGE_SYSTEM_PROMPT,
                messages=[
                    {"role": "user", "content": build_judge_prompt(question, answer, reference)}
                ],
                output_config={"format": {"type": "json_schema", "schema": VERDICT_SCHEMA}},
                # As in the generator: if the model declines, retry on the server's fallback.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except anthropic.APIError as exc:
            raise JudgeError(f"anthropic judge request failed: {exc}") from exc

        if response.stop_reason == "refusal":
            raise JudgeError("the judge model declined to grade this answer")
        if response.stop_reason == "max_tokens":
            raise JudgeError("the judge ran out of tokens before finishing its verdict")
        text = "".join(block.text for block in response.content if block.type == "text")
        try:
            return Verdict.model_validate(json.loads(text))
        except (json.JSONDecodeError, ValidationError) as exc:
            raise JudgeError(f"the judge returned an unreadable verdict: {text[:200]!r}") from exc


class JudgeSummary(BaseModel):
    """What the runner records about judged cases."""

    judge: str
    judged: int = Field(description="Answerable cases with a reference that got a verdict.")
    errors: int = Field(description="Cases with a reference where the judge failed.")
    score: float | None = Field(
        description="Mean verdict score over judged cases; None when nothing was judged."
    )


def build_judge(kind: str, *, model: str, max_tokens: int, timeout_s: float) -> Judge | None:
    """The judge `docqa eval --judge` asked for, or None for "none"."""
    if kind == "none":
        return None
    if kind == "anthropic":
        return AnthropicJudge(model=model, max_tokens=max_tokens, timeout_s=timeout_s)
    raise ValueError(f"unknown judge: {kind}")
