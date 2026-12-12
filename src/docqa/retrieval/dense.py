"""Dense retrieval behind a pluggable `Embedder` protocol.

The default embedder is latent semantic analysis (TF-IDF followed by a truncated SVD),
fitted on the corpus at startup. It needs only numpy, downloads nothing and runs
offline, which keeps tests and CI hermetic. A neural sentence-embedding model can replace it
by implementing the same two-method protocol; nothing else in the service changes.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Protocol

import numpy as np
import numpy.typing as npt

from docqa.models import Chunk, ScoredChunk
from docqa.text import tokenize

FloatArray = npt.NDArray[np.float64]


class Embedder(Protocol):
    name: str

    def fit(self, texts: Sequence[str]) -> None: ...

    def embed(self, texts: Sequence[str]) -> FloatArray:
        """Return one L2-normalized row per text."""
        ...


def _l2_normalize(m: FloatArray) -> FloatArray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


class LsaEmbedder:
    name = "lsa"

    def __init__(self, dim: int = 96) -> None:
        self.dim = dim
        self._vocab: dict[str, int] = {}
        self._idf: FloatArray = np.zeros(0)
        self._components: FloatArray = np.zeros((0, 0))

    def _tfidf(self, texts: Sequence[str]) -> FloatArray:
        m = np.zeros((len(texts), len(self._vocab)))
        for row, text in enumerate(texts):
            for term, tf in Counter(tokenize(text)).items():
                col = self._vocab.get(term)
                if col is not None:
                    m[row, col] = 1.0 + math.log(tf)  # sublinear term frequency
        return _l2_normalize(m * self._idf)

    def fit(self, texts: Sequence[str]) -> None:
        df: Counter[str] = Counter()
        for text in texts:
            df.update(set(tokenize(text)))
        self._vocab = {term: i for i, term in enumerate(sorted(df))}
        n = len(texts)
        self._idf = np.array([math.log((1 + n) / (1 + df[t])) + 1.0 for t in sorted(df)])
        matrix = self._tfidf(texts)
        # Rows of vt are orthonormal directions in term space, ordered by singular value.
        _, _, vt = np.linalg.svd(matrix, full_matrices=False)
        self._components = vt[: min(self.dim, vt.shape[0])]

    def to_arrays(self) -> dict[str, npt.NDArray[np.generic]]:
        """The fitted model as arrays, for `docqa.retrieval.persist`."""
        if self._components.size == 0:
            raise RuntimeError("LsaEmbedder.to_arrays called before fit")
        return {
            "vocab": np.array(sorted(self._vocab, key=self._vocab.__getitem__), dtype=np.str_),
            "idf": self._idf,
            "components": self._components,
        }

    @classmethod
    def from_arrays(cls, arrays: Mapping[str, npt.NDArray[np.generic]], *, dim: int) -> LsaEmbedder:
        """Restore a fitted embedder from `to_arrays` output without refitting."""
        vocab = [str(t) for t in arrays["vocab"]]
        idf = np.asarray(arrays["idf"], dtype=np.float64)
        components = np.asarray(arrays["components"], dtype=np.float64)
        if len(idf) != len(vocab) or components.ndim != 2 or components.shape[1] != len(vocab):
            raise ValueError("stored LSA model has inconsistent shapes")
        if components.shape[0] < 1:
            raise ValueError("stored LSA model has no components")
        embedder = cls(dim=dim)
        embedder._vocab = {term: i for i, term in enumerate(vocab)}
        embedder._idf = idf
        embedder._components = components
        return embedder

    @property
    def width(self) -> int:
        """Columns in each embedding: the number of fitted components (0 before fit)."""
        return int(self._components.shape[0])

    def embed(self, texts: Sequence[str]) -> FloatArray:
        if self._components.size == 0:
            raise RuntimeError("LsaEmbedder.embed called before fit")
        return _l2_normalize(self._tfidf(texts) @ self._components.T)


class DenseRetriever:
    name = "dense"

    def __init__(
        self, chunks: Sequence[Chunk], embedder: Embedder, *, matrix: FloatArray | None = None
    ) -> None:
        """Fit `embedder` on the chunks and embed them, unless `matrix` is given.

        Pass `matrix` (one row per chunk) together with an already fitted embedder to reuse
        a stored index; nothing is refitted then. The caller checks that the matrix has as
        many columns as the embedder produces (see `docqa.retrieval.persist`).
        """
        if not chunks:
            raise ValueError("DenseRetriever needs at least one chunk")
        self._chunks = list(chunks)
        self.embedder = embedder
        if matrix is None:
            texts = [c.index_text for c in self._chunks]
            embedder.fit(texts)
            matrix = embedder.embed(texts)
        elif matrix.ndim != 2 or matrix.shape[0] != len(self._chunks):
            raise ValueError("stored embedding matrix does not match the chunks")
        self._matrix = matrix

    @property
    def matrix(self) -> FloatArray:
        """One L2-normalized embedding row per chunk."""
        return self._matrix

    @property
    def chunks(self) -> Sequence[Chunk]:
        return self._chunks

    def search(self, query: str, k: int) -> list[ScoredChunk]:
        q = self.embedder.embed([query])[0]
        if not np.any(q):
            return []  # no known vocabulary: nothing meaningful to rank
        sims = self._matrix @ q
        top = np.argsort(-sims, kind="stable")[:k]
        return [ScoredChunk(chunk=self._chunks[int(i)], score=float(sims[i])) for i in top]
