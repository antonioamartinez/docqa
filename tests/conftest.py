from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import pytest

from docqa.answer.base import Draft, Passage
from docqa.config import Settings
from docqa.corpus import chunk_corpus, load_corpus
from docqa.models import Chunk
from docqa.service import QAService

FIXTURE_CORPUS = Path(__file__).parent / "fixtures" / "corpus"
REPO_ROOT = Path(__file__).resolve().parents[1]


class FakeGenerator:
    """Records calls and returns a scripted draft. No network, no keys."""

    name = "fake"

    def __init__(self, text: str = "Scripted answer. [1]", abstained: bool = False) -> None:
        self.text = text
        self.abstained = abstained
        self.calls: list[tuple[str, list[Passage]]] = []

    async def generate(self, question: str, passages: Sequence[Passage]) -> Draft:
        self.calls.append((question, list(passages)))
        return Draft(text=self.text, abstained=self.abstained)


@pytest.fixture(autouse=True)
def _no_docqa_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep DOCQA_* variables from the shell (an API key, a rate limit) out of every test."""
    for name in list(os.environ):
        if name.startswith("DOCQA_"):
            monkeypatch.delenv(name)


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None, corpus_dir=FIXTURE_CORPUS, chunk_words=40, overlap_words=10, lsa_dim=8
    )


@pytest.fixture
def chunks(settings: Settings) -> list[Chunk]:
    return chunk_corpus(
        load_corpus(settings.corpus_dir),
        max_words=settings.chunk_words,
        overlap_words=settings.overlap_words,
    )


@pytest.fixture
def fake_generator() -> FakeGenerator:
    return FakeGenerator()


@pytest.fixture
def service(settings: Settings, fake_generator: FakeGenerator) -> QAService:
    return QAService.from_settings(settings, generator=fake_generator)
