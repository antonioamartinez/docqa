"""The judge interface, its wiring into the evaluation, and the Anthropic adapter's request shape.

No test calls an API: the runner tests use `FakeJudge`, and the Anthropic adapter runs against
a fake SDK client.
"""

from __future__ import annotations

import json
import socket
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from docqa.cli import main
from docqa.config import Settings
from docqa.eval import judge as judge_module
from docqa.eval.dataset import EvalCase
from docqa.eval.judge import (
    DEFAULT_JUDGE_MODEL,
    JUDGE_SYSTEM_PROMPT,
    AnthropicJudge,
    JudgeError,
    Verdict,
    build_judge,
)
from docqa.eval.runner import run_eval
from docqa.service import QAService


class FakeJudge:
    """Grades by substring: `correct` if the reference's first word is in the answer."""

    name = "fake"

    def __init__(self, fail_on: str | None = None) -> None:
        self.fail_on = fail_on
        self.calls: list[tuple[str, str, str]] = []

    async def judge(self, question: str, answer: str, reference: str) -> Verdict:
        self.calls.append((question, answer, reference))
        if self.fail_on and self.fail_on in question:
            raise JudgeError("scripted failure")
        key = reference.split()[0].lower()
        label = "correct" if key in answer.lower() else "incorrect"
        return Verdict(label=label, reason=f"looked for {key!r}")


KETTLE = "How often should I descale the kettle?"
TIRES = "What tire pressure do road bikes need?"


def _cases() -> list[EvalCase]:
    return [
        EvalCase(id="ok", question=KETTLE, relevant_docs=["kettles"], reference="Monthly."),
        EvalCase(id="wrong", question=TIRES, relevant_docs=["bicycles"], reference="Zeppelins."),
        EvalCase(id="no-ref", question=KETTLE, relevant_docs=["kettles"]),
        EvalCase(id="neg", question="What is the airspeed of a zeppelin?", answerable=False),
    ]


def test_verdict_labels_map_to_scores():
    assert Verdict(label="correct").score == 1.0
    assert Verdict(label="partially_correct").score == 0.5
    assert Verdict(label="incorrect").score == 0.0
    with pytest.raises(ValidationError):
        Verdict.model_validate({"label": "great"})


def test_reference_answers_are_validated():
    with pytest.raises(ValidationError, match="unanswerable"):
        EvalCase(id="u", question="q", answerable=False, reference="No.")
    with pytest.raises(ValidationError, match="empty"):
        EvalCase(id="e", question="q", relevant_docs=["a"], reference="  ")
    assert EvalCase(id="a", question="q", relevant_docs=["a"]).reference is None


async def test_runner_judges_only_referenced_answerable_cases(settings, fake_generator):
    fake_generator.text = "Descale it monthly. [1]"
    service = QAService.from_settings(settings, generator=fake_generator)
    judge = FakeJudge()
    report = await run_eval(service, _cases(), judge=judge)

    assert [q for q, _, _ in judge.calls] == [KETTLE, TIRES]
    by_id = {r.id: r for r in report.results}
    assert by_id["ok"].judge_label == "correct"
    assert by_id["ok"].judge_score == 1.0
    assert by_id["wrong"].judge_score == 0.0
    assert by_id["no-ref"].judge_score is None
    assert by_id["neg"].judge_score is None
    assert report.judge is not None
    assert (report.judge.judge, report.judge.judged, report.judge.errors) == ("fake", 2, 0)
    assert report.judge.score == 0.5


async def test_refused_answerable_case_scores_zero_without_a_judge_call(settings, fake_generator):
    service = QAService.from_settings(settings, generator=fake_generator)
    service.abstain_threshold = 1.01  # coverage never exceeds 1, so this refuses everything
    judge = FakeJudge()
    report = await run_eval(service, _cases()[:1], judge=judge)
    assert judge.calls == []
    assert report.results[0].abstained
    assert report.results[0].judge_reason == "abstained"
    assert report.judge is not None
    assert report.judge.score == 0.0


async def test_judge_failures_are_counted_not_scored(service):
    report = await run_eval(service, _cases(), judge=FakeJudge(fail_on="tire"))
    failed = next(r for r in report.results if r.id == "wrong")
    assert failed.judge_score is None
    assert failed.judge_reason == "judge failed: scripted failure"
    assert report.judge is not None
    assert (report.judge.judged, report.judge.errors) == (1, 1)


async def test_without_a_judge_the_report_has_no_judge_fields(service):
    report = await run_eval(service, _cases())
    assert report.judge is None
    assert all(r.judge_score is None for r in report.results)


def test_settings_default_to_no_judge_and_sonnet(monkeypatch):
    assert Settings().judge == "none"
    assert Settings().judge_model == DEFAULT_JUDGE_MODEL == "claude-sonnet-5-5"
    monkeypatch.setenv("DOCQA_JUDGE_MODEL", "some-other-model")
    assert Settings().judge_model == "some-other-model"


def test_build_judge_none_and_unknown():
    assert build_judge("none", model="m", max_tokens=256, timeout_s=1.0) is None
    with pytest.raises(ValueError, match="unknown judge"):
        build_judge("oracle", model="m", max_tokens=256, timeout_s=1.0)


_ANTHROPIC_AUTH_ENV = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_PROFILE",
    "ANTHROPIC_IDENTITY_TOKEN",
    "ANTHROPIC_IDENTITY_TOKEN_FILE",
    "ANTHROPIC_FEDERATION_RULE_ID",
    "ANTHROPIC_ORGANIZATION_ID",
    "ANTHROPIC_SERVICE_ACCOUNT_ID",
    "ANTHROPIC_CONFIG_DIR",
)


@pytest.fixture
def no_anthropic_auth(monkeypatch, tmp_path):
    """No key, token, profile or federation settings, an empty home, and no network."""
    for name in _ANTHROPIC_AUTH_ENV:
        monkeypatch.delenv(name, raising=False)
    # The SDK also looks for a saved profile under ~/.config/anthropic (%APPDATA% on Windows).
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("APPDATA", str(tmp_path))

    def no_network(*_args, **_kwargs):
        raise AssertionError("a test tried to open a network connection")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)


def test_anthropic_judge_without_credentials_fails_when_built(no_anthropic_auth):
    with pytest.raises(JudgeError, match="ANTHROPIC_API_KEY"):
        build_judge("anthropic", model="m", max_tokens=256, timeout_s=1.0)


def test_anthropic_judge_with_a_broken_credentials_config_fails_when_built(
    no_anthropic_auth, monkeypatch, tmp_path
):
    # A config dir the user set but that holds no profile makes the SDK raise on construction.
    monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", str(tmp_path / "empty-config"))
    with pytest.raises(JudgeError, match="could not load credentials"):
        build_judge("anthropic", model="m", max_tokens=256, timeout_s=1.0)


async def test_sdk_without_credentials_raises_type_error_not_api_error(no_anthropic_auth):
    # Why the check above exists: the SDK's own error is not an APIError.
    import anthropic

    client = anthropic.AsyncAnthropic(timeout=1.0)
    with pytest.raises(TypeError, match="authentication"):
        await client.messages.create(
            model="m", max_tokens=1, messages=[{"role": "user", "content": "q"}]
        )


# ---- CLI --------------------------------------------------------------------------------


@pytest.fixture
def fixture_env(monkeypatch, settings):
    monkeypatch.setenv("DOCQA_CORPUS_DIR", str(settings.corpus_dir))
    monkeypatch.setenv("DOCQA_CHUNK_WORDS", "40")
    monkeypatch.setenv("DOCQA_OVERLAP_WORDS", "10")
    monkeypatch.setenv("DOCQA_LSA_DIM", "8")


def _write_cases(path, cases):
    path.write_text("\n".join(c.model_dump_json() for c in cases) + "\n", encoding="utf-8")


def test_cli_does_not_build_a_judge_without_reference_answers(
    fixture_env, monkeypatch, capsys, tmp_path
):
    def refuse(*_args, **_kwargs):
        raise AssertionError("judge built although no case can use it")

    monkeypatch.setattr(judge_module, "build_judge", refuse)
    cases = tmp_path / "cases.jsonl"
    _write_cases(cases, [c for c in _cases() if c.reference is None])
    code = main(["eval", "--cases", str(cases), "--retriever", "bm25", "--judge", "anthropic"])
    assert code == 0
    assert "has a reference answer; not called" in capsys.readouterr().out


def test_cli_reports_the_judge_score(fixture_env, monkeypatch, capsys, tmp_path):
    fake = FakeJudge()
    monkeypatch.setattr(judge_module, "build_judge", lambda kind, **_: fake)
    cases = tmp_path / "cases.jsonl"
    _write_cases(cases, _cases())
    out = tmp_path / "report.json"
    code = main(
        [
            "eval",
            "--cases",
            str(cases),
            "--retriever",
            "bm25",
            "--judge",
            "anthropic",
            "--json",
            str(out),
        ]
    )
    assert code == 0
    printed = capsys.readouterr().out
    assert "over 2 of 2 referenced cases, 0 failed" in printed
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved[0]["judge"]["judged"] == 2


def test_cli_default_run_judges_each_case_once_per_retriever(
    fixture_env, monkeypatch, capsys, tmp_path
):
    # The defaults are --retriever all (bm25, dense, hybrid) and no reranking, so three passes.
    monkeypatch.delenv("DOCQA_RERANKER", raising=False)
    fake = FakeJudge()
    monkeypatch.setattr(judge_module, "build_judge", lambda kind, **_: fake)
    cases = tmp_path / "cases.jsonl"
    _write_cases(cases, _cases())
    assert main(["eval", "--cases", str(cases), "--judge", "anthropic"]) == 0
    assert capsys.readouterr().out.count("over 2 of 2 referenced cases") == 3
    assert sorted(q for q, _, _ in fake.calls) == sorted([KETTLE, TIRES] * 3)


def test_cli_stops_before_evaluating_when_the_judge_has_no_credentials(
    fixture_env, no_anthropic_auth, monkeypatch, capsys, tmp_path
):
    def refuse(*_args, **_kwargs):
        raise AssertionError("evaluation started without a usable judge")

    monkeypatch.setattr(QAService, "from_settings", refuse)
    cases = tmp_path / "cases.jsonl"
    _write_cases(cases, _cases())
    code = main(["eval", "--cases", str(cases), "--retriever", "bm25", "--judge", "anthropic"])
    assert code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "ANTHROPIC_API_KEY" in captured.err


# ---- Anthropic adapter against a fake SDK client ----------------------------------------


class FakeMessages:
    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.kwargs: dict[str, Any] = {}

    async def create(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        if self.error:
            raise self.error
        return self.response


def _client(messages: FakeMessages) -> Any:
    return SimpleNamespace(beta=SimpleNamespace(messages=messages))


def _response(text: str, stop_reason: str = "end_turn") -> Any:
    return SimpleNamespace(
        stop_reason=stop_reason,
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text=text),
        ],
    )


async def test_anthropic_judge_request_shape_and_verdict():
    messages = FakeMessages(_response('{"label": "partially_correct", "reason": "half"}'))
    judge = AnthropicJudge(client=_client(messages))
    verdict = await judge.judge("How often?", "Sometimes. [1]", "Monthly.")
    assert verdict == Verdict(label="partially_correct", reason="half")
    sent = messages.kwargs
    assert sent["model"] == "claude-sonnet-5-5"
    assert sent["system"] == JUDGE_SYSTEM_PROMPT
    assert sent["fallbacks"] == "default"
    schema = sent["output_config"]["format"]["schema"]
    assert schema["properties"]["label"]["enum"] == ["correct", "partially_correct", "incorrect"]
    assert schema["additionalProperties"] is False
    prompt = sent["messages"][0]["content"]
    assert "<reference_answer>\nMonthly.\n</reference_answer>" in prompt
    assert "<system_answer>\nSometimes. [1]\n</system_answer>" in prompt


async def test_anthropic_judge_model_is_configurable():
    messages = FakeMessages(_response('{"label": "correct", "reason": "ok"}'))
    await AnthropicJudge(model="claude-opus-5-5", client=_client(messages)).judge("q", "a", "r")
    assert messages.kwargs["model"] == "claude-opus-5-5"


@pytest.mark.parametrize(
    ("response", "match"),
    [
        (_response("", "refusal"), "declined"),
        (_response('{"label": "corr', "max_tokens"), "ran out of tokens"),
        (_response("not json"), "unreadable"),
        (_response('{"label": "excellent", "reason": ""}'), "unreadable"),
    ],
    ids=["refusal", "max-tokens", "not-json", "bad-label"],
)
async def test_anthropic_judge_raises_on_unusable_responses(response, match):
    judge = AnthropicJudge(client=_client(FakeMessages(response)))
    with pytest.raises(JudgeError, match=match):
        await judge.judge("q", "a", "r")


async def test_anthropic_judge_wraps_sdk_errors():
    import anthropic

    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    error = anthropic.APIConnectionError(request=request)
    judge = AnthropicJudge(client=_client(FakeMessages(error=error)))
    with pytest.raises(JudgeError, match="request failed"):
        await judge.judge("q", "a", "r")
