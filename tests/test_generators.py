"""Provider adapters are tested against fakes: no network and no API keys in CI."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from docqa.answer.anthropic_gen import AnthropicGenerator
from docqa.answer.base import NO_ANSWER, GeneratorError, Passage
from docqa.answer.extractive import ExtractiveGenerator
from docqa.answer.ollama_gen import OllamaGenerator
from docqa.answer.prompt import SYSTEM_PROMPT, build_user_prompt
from docqa.models import Chunk


def _passages() -> list[Passage]:
    c1 = Chunk(
        id="k#0",
        doc_id="k",
        title="Kettles",
        section="Descaling",
        text="Descale the kettle monthly with white vinegar. Rinse it twice before use.",
    )
    c2 = Chunk(
        id="b#0",
        doc_id="b",
        title="Bikes",
        section="Tires",
        text="Check tire pressure weekly. Road tires run between 80 and 110 psi.",
    )
    return [Passage(1, c1), Passage(2, c2)]


def test_prompt_numbers_passages_and_states_the_abstain_phrase():
    prompt = build_user_prompt("How often?", _passages())
    assert "[1] Kettles > Descaling" in prompt
    assert "[2] Bikes > Tires" in prompt
    assert prompt.endswith("Question: How often?")
    assert NO_ANSWER in SYSTEM_PROMPT


async def test_extractive_quotes_best_sentence_with_citation():
    gen = ExtractiveGenerator(idf=lambda _: 1.0)
    draft = await gen.generate("How often should I descale the kettle?", _passages())
    assert draft.text.startswith("Descale the kettle monthly with white vinegar. [1]")
    assert not draft.abstained


async def test_extractive_abstains_without_overlap():
    draft = await ExtractiveGenerator(idf=lambda _: 1.0).generate("zeppelin altitude", _passages())
    assert draft.abstained
    assert draft.text == NO_ANSWER


async def test_extractive_skips_code_like_fragments():
    code = Chunk(
        id="c#0",
        doc_id="c",
        title="Code",
        section="Example",
        text="def descale(kettle): return kettle.clean(vinegar=True) # descale kettle",
    )
    draft = await ExtractiveGenerator(idf=lambda _: 1.0).generate(
        "descale kettle", [Passage(1, code)]
    )
    assert draft.abstained


# ---- Anthropic -------------------------------------------------------------------------


class FakeAnthropicMessages:
    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.kwargs: dict[str, Any] = {}

    async def create(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        if self.error:
            raise self.error
        return self.response


def _fake_client(messages: FakeAnthropicMessages) -> Any:
    return SimpleNamespace(beta=SimpleNamespace(messages=messages))


def _response(text: str, stop_reason: str = "end_turn") -> Any:
    return SimpleNamespace(
        stop_reason=stop_reason,
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text=text),
        ],
    )


async def test_anthropic_sends_grounded_prompt_and_returns_text():
    messages = FakeAnthropicMessages(_response("Monthly. [1]"))
    gen = AnthropicGenerator(model="claude-opus-5-5", client=_fake_client(messages))
    draft = await gen.generate("How often?", _passages())
    assert draft.text == "Monthly. [1]"
    assert messages.kwargs["model"] == "claude-opus-5-5"
    assert messages.kwargs["system"] == SYSTEM_PROMPT
    assert messages.kwargs["fallbacks"] == "default"
    assert "[1] Kettles > Descaling" in messages.kwargs["messages"][0]["content"]


@pytest.mark.parametrize(
    "response",
    [_response("", "refusal"), _response(NO_ANSWER), _response("   ")],
    ids=["refusal", "model-says-no-answer", "empty"],
)
async def test_anthropic_maps_non_answers_to_abstention(response):
    gen = AnthropicGenerator(model="m", client=_fake_client(FakeAnthropicMessages(response)))
    draft = await gen.generate("q", _passages())
    assert draft.abstained


async def test_anthropic_flags_an_answer_cut_off_at_max_tokens():
    response = _response("Descale monthly [1]. Rinse it", "max_tokens")
    gen = AnthropicGenerator(model="m", client=_fake_client(FakeAnthropicMessages(response)))
    draft = await gen.generate("q", _passages())
    assert draft.truncated
    assert not draft.abstained
    assert draft.text == "Descale monthly [1]. Rinse it"


async def test_anthropic_complete_answer_is_not_truncated():
    gen = AnthropicGenerator(
        model="m", client=_fake_client(FakeAnthropicMessages(_response("Monthly. [1]")))
    )
    assert not (await gen.generate("q", _passages())).truncated


async def test_anthropic_wraps_sdk_errors():
    import anthropic

    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    error = anthropic.APIConnectionError(request=request)
    gen = AnthropicGenerator(model="m", client=_fake_client(FakeAnthropicMessages(error=error)))
    with pytest.raises(GeneratorError):
        await gen.generate("q", _passages())


# ---- Ollama ----------------------------------------------------------------------------


def _ollama(handler) -> OllamaGenerator:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return OllamaGenerator(base_url="http://ollama.test/", model="llama3.2", client=client)


async def test_ollama_posts_chat_request_and_reads_message():
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200, json={"message": {"role": "assistant", "content": "Weekly. [2]"}}
        )

    draft = await _ollama(handler).generate("How often check tires?", _passages())
    assert draft.text == "Weekly. [2]"
    assert seen["url"] == "http://ollama.test/api/chat"
    assert seen["body"]["stream"] is False
    assert [m["role"] for m in seen["body"]["messages"]] == ["system", "user"]


@pytest.mark.parametrize(("done_reason", "truncated"), [("length", True), ("stop", False)])
async def test_ollama_flags_an_answer_cut_off_at_the_length_limit(done_reason, truncated):
    body = {
        "message": {"role": "assistant", "content": "Check tires weekly [2]. Road tires"},
        "done": True,
        "done_reason": done_reason,
    }
    draft = await _ollama(lambda _: httpx.Response(200, json=body)).generate("q", _passages())
    assert draft.truncated is truncated
    assert not draft.abstained


async def test_ollama_http_errors_become_generator_errors():
    gen = _ollama(lambda _: httpx.Response(500, text="boom"))
    with pytest.raises(GeneratorError):
        await gen.generate("q", _passages())


async def test_ollama_malformed_payload_becomes_generator_error():
    gen = _ollama(lambda _: httpx.Response(200, json={"unexpected": True}))
    with pytest.raises(GeneratorError):
        await gen.generate("q", _passages())


# ---- Factory ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "expected"),
    [("extractive", "extractive"), ("ollama", "ollama"), ("anthropic", "anthropic")],
)
def test_factory_builds_the_configured_generator(monkeypatch, kind, expected):
    from docqa.answer.factory import build_generator
    from docqa.config import Settings

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-used")
    generator = build_generator(Settings(generator=kind), idf=lambda _: 1.0)
    assert generator.name == expected
