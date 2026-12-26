"""The generator contract. Every answer provider, local or remote, implements `Generator`."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from docqa.models import Chunk

NO_ANSWER = "I don't know based on the provided documents."


class GeneratorError(RuntimeError):
    """A provider failed (network, auth, rate limit). Mapped to HTTP 502 by the API."""


@dataclass(frozen=True)
class Passage:
    number: int  # 1-based, matches the [n] markers the generator must use
    chunk: Chunk


@dataclass(frozen=True)
class Draft:
    text: str
    abstained: bool = False
    truncated: bool = False  # the provider stopped at its output token limit


class Generator(Protocol):
    name: str

    async def generate(self, question: str, passages: Sequence[Passage]) -> Draft: ...


def is_no_answer(text: str) -> bool:
    return text.strip().lower().startswith("i don't know")
