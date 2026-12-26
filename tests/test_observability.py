import json
import logging
import subprocess
import sys
import textwrap
from collections.abc import Iterator

import httpx
import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from docqa.answer.base import GeneratorError
from docqa.api import create_app
from docqa.cli import main
from docqa.config import Settings
from docqa.observability import (
    build_tracer_provider,
    configure_logging,
    configure_tracing,
    logger,
)
from docqa.service import QAService
from tests.conftest import FIXTURE_CORPUS, FakeGenerator
from tests.test_rerank import KeywordReranker

QUESTION = "How often should I descale the kettle?"

# OpenTelemetry allows one global tracer provider per process, so every test shares it.
_EXPORTER = InMemorySpanExporter()
_provider = TracerProvider()
_provider.add_span_processor(SimpleSpanProcessor(_EXPORTER))
trace.set_tracer_provider(_provider)


@pytest.fixture
def spans() -> Iterator[InMemorySpanExporter]:
    _EXPORTER.clear()
    yield _EXPORTER
    _EXPORTER.clear()


@pytest.fixture
def restore_logger() -> Iterator[None]:
    saved = (logger.handlers[:], logger.level, logger.propagate)
    yield
    logger.handlers[:], logger.level, logger.propagate = saved


def by_name(exporter: InMemorySpanExporter) -> dict[str, ReadableSpan]:
    return {s.name: s for s in exporter.get_finished_spans()}


def parent_of(span: ReadableSpan) -> int | None:
    return span.parent.span_id if span.parent else None


async def test_ask_records_retrieve_and_generate_under_one_ask_span(service, spans):
    await service.ask(QUESTION)
    found = by_name(spans)
    assert set(found) == {"docqa.ask", "docqa.retrieve", "docqa.generate"}
    root = found["docqa.ask"]
    assert parent_of(found["docqa.retrieve"]) == root.context.span_id
    assert parent_of(found["docqa.generate"]) == root.context.span_id
    assert root.attributes["docqa.abstained"] is False
    assert root.attributes["docqa.grounded"] is True
    assert root.attributes["docqa.citations"] == 1
    assert found["docqa.retrieve"].attributes["docqa.hits"] == 4
    assert found["docqa.generate"].attributes["docqa.generator"] == "fake"


@pytest.mark.parametrize(
    ("question", "reason"),
    [
        ("What is the airspeed of an unladen kettle?", "coverage"),
        ("What is the airspeed of an unladen zeppelin?", "no_hits"),
    ],
)
async def test_abstaining_early_records_the_reason_and_skips_generate(
    service, spans, question, reason
):
    await service.ask(question)
    found = by_name(spans)
    assert "docqa.generate" not in found
    assert found["docqa.ask"].attributes["docqa.abstain_reason"] == reason


async def test_generator_abstention_is_its_own_reason(settings, spans):
    svc = QAService.from_settings(settings, generator=FakeGenerator("No.", abstained=True))
    await svc.ask(QUESTION)
    found = by_name(spans)
    assert found["docqa.generate"].attributes["docqa.abstained"] is True
    assert found["docqa.ask"].attributes["docqa.abstain_reason"] == "generator"


async def test_rerank_span_nests_under_retrieve_across_the_worker_thread(settings, spans):
    svc = QAService.from_settings(
        settings.model_copy(update={"rerank_threshold": None}),
        generator=FakeGenerator(),
        reranker=KeywordReranker("kettle"),
    )
    await svc.ask(QUESTION)
    found = by_name(spans)
    assert parent_of(found["docqa.rerank"]) == found["docqa.retrieve"].context.span_id
    assert found["docqa.rerank"].attributes["docqa.reranker"] == "keyword"


async def test_generator_failure_marks_the_spans_as_errors(service, fake_generator, spans):
    async def boom(*_args, **_kwargs):
        raise GeneratorError("upstream down")

    fake_generator.generate = boom
    with pytest.raises(GeneratorError):
        await service.ask(QUESTION)
    found = by_name(spans)
    assert found["docqa.generate"].status.status_code is StatusCode.ERROR
    assert found["docqa.ask"].status.status_code is StatusCode.ERROR


@pytest.mark.usefixtures("restore_logger")
async def test_json_log_line_carries_fields_and_trace_id_but_not_the_question(
    settings, service, spans, capsys
):
    configure_logging(settings)
    await service.ask(QUESTION)
    lines = capsys.readouterr().err.strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["level"] == "INFO"
    assert record["message"] == "ask finished"
    assert record["abstained"] is False
    assert record["abstain_reason"] is None
    assert record["question_chars"] == len(QUESTION)
    assert record["trace_id"] == trace.format_trace_id(by_name(spans)["docqa.ask"].context.trace_id)
    assert "descale" not in lines[0]


@pytest.mark.usefixtures("restore_logger")
async def test_text_format_and_level_are_configurable(settings, service, capsys):
    configure_logging(settings.model_copy(update={"log_format": "text"}))
    await service.ask(QUESTION)
    assert "ask finished retriever=hybrid generator=fake" in capsys.readouterr().err

    configure_logging(settings.model_copy(update={"log_level": "WARNING"}))
    await service.ask(QUESTION)
    assert capsys.readouterr().err == ""


@pytest.mark.usefixtures("restore_logger")
def test_json_log_outside_a_span_includes_the_exception_and_no_trace_id(settings, capsys):
    configure_logging(settings)
    try:
        raise ValueError("bad corpus")
    except ValueError:
        logger.exception("load failed", extra={"path": "data/corpus"})
    record = json.loads(capsys.readouterr().err)
    assert record["path"] == "data/corpus"
    assert "ValueError: bad corpus" in record["exception"]
    assert "trace_id" not in record


async def test_provider_failure_is_logged_inside_the_failed_trace(
    settings, service, fake_generator, spans, caplog
):
    async def boom(*_args, **_kwargs):
        raise GeneratorError("upstream down")

    fake_generator.generate = boom
    app = create_app(settings, service=service)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c,
    ):
        with caplog.at_level(logging.WARNING, logger="docqa"):
            res = await c.post("/ask", json={"question": QUESTION})
    assert res.status_code == 502
    [record] = [r for r in caplog.records if r.message == "ask failed"]
    assert record.error == "upstream down"  # type: ignore[attr-defined]
    assert record.generator == "fake"  # type: ignore[attr-defined]
    failed = by_name(spans)["docqa.ask"]
    assert failed.status.status_code is StatusCode.ERROR


def test_log_level_is_case_insensitive():
    assert Settings(log_level="info").log_level == "INFO"


def test_with_default_settings_spans_are_no_ops_and_logs_have_no_trace_id():
    # A fresh process, because this test module installs an SDK provider for the others.
    script = textwrap.dedent(
        f"""
        import asyncio
        from opentelemetry import trace
        from docqa.config import Settings
        from docqa.observability import configure_logging, configure_tracing
        from docqa.service import QAService

        settings = Settings(corpus_dir={str(FIXTURE_CORPUS)!r})
        configure_logging(settings)
        configure_tracing(settings)
        asyncio.run(QAService.from_settings(settings).ask({QUESTION!r}))
        assert not trace.get_current_span().is_recording()
        assert type(trace.get_tracer_provider()).__name__ == "ProxyTracerProvider"
        """
    )
    run = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True, timeout=60
    )
    record = json.loads(run.stderr.strip().splitlines()[-1])
    assert record["message"] == "ask finished"
    assert "trace_id" not in record


def test_tracing_is_off_by_default():
    assert Settings().tracing == "off"
    assert build_tracer_provider(Settings()) is None
    configure_tracing(Settings())
    assert trace.get_tracer_provider() is _provider


def test_configure_tracing_installs_the_provider(monkeypatch):
    installed = []
    monkeypatch.setattr(trace, "set_tracer_provider", installed.append)
    configure_tracing(Settings(tracing="console"))
    [provider] = installed
    assert isinstance(provider, TracerProvider)
    provider.shutdown()


@pytest.mark.parametrize("kind", ["console", "otlp"])
def test_tracing_builds_an_sdk_provider_without_a_collector(kind, monkeypatch):
    monkeypatch.setenv("OTEL_SERVICE_NAME", "docqa-test")
    provider = build_tracer_provider(Settings(tracing=kind))
    assert isinstance(provider, TracerProvider)
    assert provider.resource.attributes["service.name"] == "docqa-test"
    provider.shutdown()


@pytest.mark.usefixtures("restore_logger")
def test_serve_sets_up_logs_and_tracing_before_starting(monkeypatch):
    import uvicorn

    from docqa import observability

    calls: list[str] = []
    monkeypatch.setenv("DOCQA_LOG_FORMAT", "text")
    monkeypatch.setattr(observability, "configure_tracing", lambda s: calls.append(s.tracing))
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: calls.append(kw["port"]))
    assert main(["serve", "--port", "9001"]) == 0
    assert calls == ["off", 9001]
    assert isinstance(logger.handlers[0].formatter, observability.TextFormatter)


def test_ask_sets_up_tracing_and_prints_only_the_answer(monkeypatch, capsys):
    from docqa import observability

    calls: list[str] = []
    monkeypatch.setenv("DOCQA_CORPUS_DIR", str(FIXTURE_CORPUS))
    monkeypatch.setattr(observability, "configure_tracing", lambda s: calls.append(s.tracing))
    assert main(["ask", QUESTION]) == 0
    out, err = capsys.readouterr()
    assert json.loads(out)["question"] == QUESTION
    assert err == ""
    assert calls == ["off"]
