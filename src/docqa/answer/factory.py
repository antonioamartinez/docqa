from __future__ import annotations

from collections.abc import Callable

from docqa.answer.base import Generator
from docqa.config import Settings


def build_generator(settings: Settings, idf: Callable[[str], float]) -> Generator:
    if settings.generator == "anthropic":
        from docqa.answer.anthropic_gen import AnthropicGenerator

        return AnthropicGenerator(
            model=settings.anthropic_model,
            max_tokens=settings.anthropic_max_tokens,
            timeout_s=settings.request_timeout_s,
        )
    if settings.generator == "ollama":
        from docqa.answer.ollama_gen import OllamaGenerator

        return OllamaGenerator(
            base_url=settings.ollama_url,
            model=settings.ollama_model,
            timeout_s=settings.request_timeout_s,
        )
    from docqa.answer.extractive import ExtractiveGenerator

    return ExtractiveGenerator(idf)
