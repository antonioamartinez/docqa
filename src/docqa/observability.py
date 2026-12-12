"""Structured logs and OpenTelemetry tracing.

The package depends only on `opentelemetry-api`, whose default tracer does nothing, so spans
cost almost nothing and need no collector until tracing is switched on. `DOCQA_TRACING=otlp`
or `console` installs the SDK's tracer provider; both need the `otel` extra
(`uv sync --extra otel`). The OTLP exporter reads the standard `OTEL_EXPORTER_OTLP_*`
variables, so it points wherever any other OpenTelemetry service would.

Logs go through the standard library under the `docqa` logger. `configure_logging` gives that
logger one stderr handler that writes one JSON object per line (or plain text), with the
current trace and span ids attached so a log line can be found from its trace and back.
Only `docqa serve` calls it (`docqa ask` sets up tracing alone); elsewhere the logger stays
unconfigured.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from opentelemetry import trace

from docqa import __version__
from docqa.config import Settings

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import TracerProvider

tracer = trace.get_tracer("docqa", __version__)
logger = logging.getLogger("docqa")

# Attributes every LogRecord has; anything else on a record came from `extra=`.
_RECORD_FIELDS = frozenset(vars(logging.makeLogRecord({}))) | {"message", "asctime"}


def _extra_fields(record: logging.LogRecord) -> dict[str, Any]:
    return {k: v for k, v in vars(record).items() if k not in _RECORD_FIELDS}


def _trace_fields() -> dict[str, str]:
    ctx = trace.get_current_span().get_span_context()
    if not ctx.is_valid:
        return {}
    return {
        "trace_id": trace.format_trace_id(ctx.trace_id),
        "span_id": trace.format_span_id(ctx.span_id),
    }


class JsonFormatter(logging.Formatter):
    """One JSON object per line: time, level, logger, message, then the `extra=` fields."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            **_extra_fields(record),
            **_trace_fields(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


class TextFormatter(logging.Formatter):
    """Human-readable lines for local runs: the message followed by key=value fields."""

    def __init__(self) -> None:
        super().__init__("%(asctime)s %(levelname)s %(name)s %(message)s")

    def format(self, record: logging.LogRecord) -> str:
        line = super().format(record)
        fields = {**_extra_fields(record), **_trace_fields()}
        if fields:
            line += " " + " ".join(f"{k}={v}" for k, v in fields.items())
        return line


def configure_logging(settings: Settings) -> None:
    """Send `docqa` logs to stderr in the configured format. Safe to call more than once."""
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter() if settings.log_format == "json" else TextFormatter())
    logger.handlers[:] = [handler]
    logger.setLevel(settings.log_level)
    # Own the output: without this, an application that also configures the root logger
    # would print every line twice.
    logger.propagate = False


def build_tracer_provider(settings: Settings) -> TracerProvider | None:
    """The SDK tracer provider for `settings.tracing`, or None when tracing is off."""
    if settings.tracing == "off":
        return None
    try:
        from opentelemetry.sdk.resources import SERVICE_NAME, SERVICE_VERSION, Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import (
            BatchSpanProcessor,
            ConsoleSpanExporter,
            SpanExporter,
        )
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise RuntimeError("DOCQA_TRACING needs the 'otel' extra: uv sync --extra otel") from exc

    exporter: SpanExporter
    if settings.tracing == "console":
        exporter = ConsoleSpanExporter(out=sys.stderr)
    else:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        exporter = OTLPSpanExporter()  # endpoint and headers come from OTEL_EXPORTER_OTLP_*

    resource = Resource.create(
        {
            SERVICE_NAME: os.environ.get("OTEL_SERVICE_NAME", "docqa"),
            SERVICE_VERSION: __version__,
        }
    )
    provider = TracerProvider(resource=resource)
    provider.add_span_processor(BatchSpanProcessor(exporter))
    return provider


def configure_tracing(settings: Settings) -> None:
    """Install the tracer provider for `settings.tracing`. With tracing off, spans stay no-ops.

    The SDK flushes buffered spans when the process exits.
    """
    provider = build_tracer_provider(settings)
    if provider is not None:
        trace.set_tracer_provider(provider)
