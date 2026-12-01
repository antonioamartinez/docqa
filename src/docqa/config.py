"""Runtime configuration, read from environment variables prefixed with DOCQA_."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

RetrieverKind = Literal["bm25", "dense", "hybrid"]
GeneratorKind = Literal["extractive", "anthropic", "ollama"]
RerankerKind = Literal["none", "cross-encoder"]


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

    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"
    request_timeout_s: float = 60.0
