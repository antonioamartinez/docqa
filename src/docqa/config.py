"""Runtime configuration, read from environment variables prefixed with DOCQA_."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

RetrieverKind = Literal["bm25", "dense", "hybrid"]
GeneratorKind = Literal["extractive", "anthropic", "ollama"]
RerankerKind = Literal["none", "cross-encoder"]
TracingKind = Literal["off", "otlp", "console"]
JudgeKind = Literal["none", "anthropic"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]
LogFormat = Literal["json", "text"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DOCQA_", env_file=".env", extra="ignore")

    corpus_dir: Path = Path("data/corpus")
    retriever: RetrieverKind = "hybrid"
    generator: GeneratorKind = "extractive"

    top_k: int = Field(default=4, ge=1, le=10)
    abstain_threshold: float = Field(default=0.5, ge=0.0, le=1.0)

    chunk_words: int = Field(default=160, ge=20)
    overlap_words: int = Field(default=30, ge=0)
    lsa_dim: int = Field(default=96, ge=2)
    # Off by default: the index is built in memory at startup. Set a directory to save the
    # BM25 index and LSA matrix there and reuse them while the corpus and settings match.
    index_dir: Path | None = None

    # Off by default: the cross-encoder needs the optional 'rerank' extra and a model download.
    reranker: RerankerKind = "none"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    rerank_candidates: int = Field(default=10, ge=1, le=100)
    rerank_cache_dir: Path | None = None
    # With reranking on, answer only when the top passage's reranker score reaches this value.
    # None keeps the word-coverage check. -0.7 is what `docqa calibrate` fitted on
    # data/eval/calibration.jsonl, a set the reported evaluations do not include.
    rerank_threshold: float | None = -0.7

    anthropic_model: str = "claude-opus-5-5"
    anthropic_max_tokens: int = 1024

    # Used by `docqa eval --judge anthropic` only; each judged case is a paid API call.
    judge: JudgeKind = "none"
    judge_model: str = "claude-sonnet-5-5"
    judge_max_tokens: int = Field(default=4096, ge=256)

    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"
    request_timeout_s: float = 60.0

    # Off by default. With a key set, every route but /health and the API docs needs an
    # `X-API-Key` header that matches it.
    api_key: SecretStr | None = None
    # Off by default. With a limit set, each client address gets this many /search and /ask
    # requests per rolling minute, then a 429.
    rate_limit_per_minute: int | None = Field(default=None, ge=1)

    # Off by default: spans are no-ops and no collector is needed. "otlp" and "console" need
    # the optional 'otel' extra; "otlp" reads the standard OTEL_EXPORTER_OTLP_* variables.
    tracing: TracingKind = "off"
    log_level: LogLevel = "INFO"
    log_format: LogFormat = "json"

    @field_validator("api_key")
    @classmethod
    def _reject_blank_api_key(cls, value: SecretStr | None) -> SecretStr | None:
        # An empty DOCQA_API_KEY would otherwise read as "no key" and leave every route open.
        if value is not None and not value.get_secret_value().strip():
            raise ValueError("api_key is blank; unset DOCQA_API_KEY to turn auth off")
        return value

    @field_validator("log_level", mode="before")
    @classmethod
    def _upper_log_level(cls, value: object) -> object:
        return value.upper() if isinstance(value, str) else value
