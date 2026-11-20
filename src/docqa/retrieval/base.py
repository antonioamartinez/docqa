"""The retriever contract shared by lexical, dense and hybrid implementations."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from docqa.models import Chunk, ScoredChunk


class Retriever(Protocol):
    name: str

    @property
    def chunks(self) -> Sequence[Chunk]: ...

    def search(self, query: str, k: int) -> list[ScoredChunk]: ...
