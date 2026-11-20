"""An offline, deterministic generator that answers by quoting the best-matching sentences.

It is the default because it needs no model, no network and no key, it cannot invent
facts, and its citations are correct by construction. It is also the baseline the LLM
providers have to beat on the evaluation set.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from docqa.answer.base import NO_ANSWER, Draft, Passage
from docqa.text import split_sentences, tokenize

_CODE_CHARS = frozenset("()[]{}=#<>")


def _looks_like_prose(sentence: str) -> bool:
    """Skip fragments of code listings that the sentence splitter could not separate."""
    words = len(sentence.split())
    if words < 4 or words > 60:
        return False
    letters = sum(ch.isalpha() or ch.isspace() for ch in sentence)
    code = sum(ch in _CODE_CHARS for ch in sentence)
    return letters / len(sentence) >= 0.75 and code / len(sentence) <= 0.03


class ExtractiveGenerator:
    name = "extractive"

    def __init__(
        self,
        idf: Callable[[str], float],
        *,
        max_sentences: int = 2,
        relative_cutoff: float = 0.7,
    ) -> None:
        self._idf = idf
        self.max_sentences = max_sentences
        # A supporting sentence must score at least this share of the best one; otherwise
        # the answer is a single sentence rather than padded with a weak second citation.
        self.relative_cutoff = relative_cutoff

    def _score(self, q_terms: set[str], sentence: str) -> float:
        s_terms = set(tokenize(sentence))
        overlap = sum(self._idf(t) for t in q_terms & s_terms)
        return overlap / math.sqrt(len(s_terms) + 1)

    async def generate(self, question: str, passages: Sequence[Passage]) -> Draft:
        q_terms = set(tokenize(question))
        scored: list[tuple[float, int, int, str]] = []
        for p in passages:
            for pos, sentence in enumerate(split_sentences(p.chunk.text)):
                if _looks_like_prose(sentence):
                    score = self._score(q_terms, sentence)
                    if score > 0:
                        scored.append((score, p.number, pos, sentence))
        if not scored:
            return Draft(text=NO_ANSWER, abstained=True)
        scored.sort(key=lambda t: (-t[0], t[1], t[2]))
        top = scored[0][0]
        best = [t for t in scored[: self.max_sentences] if t[0] >= self.relative_cutoff * top]
        best.sort(key=lambda t: (t[1], t[2]))  # read in document order
        return Draft(text=" ".join(f"{s} [{n}]" for _, n, _, s in best))
