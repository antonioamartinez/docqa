# syntax=docker/dockerfile:1.7

# ---- build stage: resolve the locked dependencies into a virtualenv -----------------
FROM python:3.13-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.11.32 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never
WORKDIR /app

# Dependencies first, so source edits do not invalidate this layer. The image leaves out the
# optional reranker (onnxruntime plus a model download); add `--extra rerank` to include it.
# The `otel` extra is in so DOCQA_TRACING=otlp works without a rebuild; tracing is off unless set.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --extra anthropic --extra otel --no-install-project

COPY src ./src
RUN uv sync --locked --no-dev --extra anthropic --extra otel --no-editable

# ---- runtime stage: no build tools, non-root user ----------------------------------
FROM python:3.13-slim
RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
COPY data/corpus ./data/corpus
ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["docqa", "serve", "--host", "0.0.0.0", "--port", "8000"]
