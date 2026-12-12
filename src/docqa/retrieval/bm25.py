"""Okapi BM25 over an in-memory inverted index.

Lexical retrieval is the strong baseline for technical documentation: questions tend to
reuse exact identifiers (`__exit__`, `default_factory`) that a dense model may blur.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence

import numpy as np
import numpy.typing as npt

from docqa.models import Chunk, ScoredChunk
from docqa.text import tokenize


class BM25Retriever:
    name = "bm25"

    def __init__(self, chunks: Sequence[Chunk], *, k1: float = 1.5, b: float = 0.75) -> None:
        if not chunks:
            raise ValueError("BM25Retriever needs at least one chunk")
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths: list[int] = []
        for idx, chunk in enumerate(chunks):
            counts = Counter(tokenize(chunk.index_text))
            lengths.append(sum(counts.values()))
            for term, tf in counts.items():
                postings[term].append((idx, tf))
        self._set_index(chunks, postings, lengths, k1=k1, b=b)

    def _set_index(
        self,
        chunks: Sequence[Chunk],
        postings: Mapping[str, list[tuple[int, int]]],
        lengths: list[int],
        *,
        k1: float,
        b: float,
    ) -> None:
        self._chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self._postings = dict(postings)
        self._lengths = lengths
        n = len(self._chunks)
        self._avg_len = sum(self._lengths) / n
        self.idf: dict[str, float] = {
            term: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5))
            for term, p in self._postings.items()
        }
        self._max_idf = math.log(1 + (n + 0.5) / 0.5)

    def to_arrays(self) -> dict[str, npt.NDArray[np.generic]]:
        """The tokenized index as flat arrays, for `docqa.retrieval.persist`.

        Postings are stored term by term: `offsets[i]:offsets[i + 1]` slices `postings` for
        `terms[i]`, and each posting row is (chunk index, term frequency).
        """
        terms = sorted(self._postings)
        offsets = np.zeros(len(terms) + 1, dtype=np.int64)
        rows: list[tuple[int, int]] = []
        for i, term in enumerate(terms):
            rows.extend(self._postings[term])
            offsets[i + 1] = len(rows)
        return {
            "terms": np.array(terms, dtype=np.str_),
            "offsets": offsets,
            "postings": np.array(rows, dtype=np.int64).reshape(-1, 2),
            "lengths": np.array(self._lengths, dtype=np.int64),
        }

    @classmethod
    def from_arrays(
        cls,
        chunks: Sequence[Chunk],
        arrays: Mapping[str, npt.NDArray[np.generic]],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> BM25Retriever:
        """Rebuild a retriever from `to_arrays` output without tokenizing the chunks again."""
        lengths = [int(n) for n in arrays["lengths"]]
        if not chunks or len(lengths) != len(chunks):
            raise ValueError("stored BM25 index does not match the chunks")
        terms = [str(t) for t in arrays["terms"]]
        offsets = np.asarray(arrays["offsets"])
        rows = np.asarray(arrays["postings"])
        if rows.ndim != 2 or rows.shape[1] != 2:
            raise ValueError("stored BM25 postings must have two columns")
        if (
            offsets.ndim != 1
            or len(offsets) != len(terms) + 1
            or offsets[0] != 0
            or np.any(np.diff(offsets) < 0)
            or offsets[-1] != len(rows)
        ):
            raise ValueError("stored BM25 offsets do not match the postings")
        if len(rows) and (rows[:, 0].min() < 0 or rows[:, 0].max() >= len(chunks)):
            raise ValueError("stored BM25 postings point past the chunks")
        if len(rows) and rows[:, 1].min() < 1:
            raise ValueError("stored BM25 term frequencies must be at least 1")
        expected = np.bincount(rows[:, 0], weights=rows[:, 1], minlength=len(chunks))
        if not np.array_equal(np.asarray(lengths, dtype=np.float64), expected):
            raise ValueError("stored BM25 lengths do not match the postings")
        postings = {
            term: [(int(i), int(tf)) for i, tf in rows[offsets[n] : offsets[n + 1]]]
            for n, term in enumerate(terms)
        }
        retriever = cls.__new__(cls)
        retriever._set_index(chunks, postings, lengths, k1=k1, b=b)
        return retriever

    @property
    def chunks(self) -> Sequence[Chunk]:
        return self._chunks

    def term_idf(self, term: str) -> float:
        """IDF for a normalized term; unseen terms get the maximum (they are maximally rare)."""
        return self.idf.get(term, self._max_idf)

    def search(self, query: str, k: int) -> list[ScoredChunk]:
        scores: dict[int, float] = defaultdict(float)
        for term in set(tokenize(query)):
            postings = self._postings.get(term)
            if not postings:
                continue
            idf = self.idf[term]
            for idx, tf in postings:
                norm = self.k1 * (1 - self.b + self.b * self._lengths[idx] / self._avg_len)
                scores[idx] += idf * tf * (self.k1 + 1) / (tf + norm)
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        return [ScoredChunk(chunk=self._chunks[i], score=s) for i, s in ranked]
