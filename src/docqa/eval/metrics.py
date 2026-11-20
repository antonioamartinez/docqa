"""Pure metric functions. Kept separate from the runner so each is trivially unit-tested."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence


def dedupe(items: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(items))


def recall_at_k(ranked_docs: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """1.0 if any relevant document appears in the first k results, else 0.0."""
    rel = set(relevant)
    return 1.0 if any(d in rel for d in ranked_docs[:k]) else 0.0


def reciprocal_rank(ranked_docs: Sequence[str], relevant: Iterable[str]) -> float:
    rel = set(relevant)
    for rank, doc in enumerate(ranked_docs, start=1):
        if doc in rel:
            return 1.0 / rank
    return 0.0


def keyword_recall(answer: str, keywords: Sequence[str]) -> float:
    """Share of expected keywords present in the answer (case-insensitive substring match)."""
    if not keywords:
        return 1.0
    lowered = answer.lower()
    return sum(k.lower() in lowered for k in keywords) / len(keywords)


def precision(hits: int, total: int) -> float:
    return hits / total if total else 0.0


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def percentile(values: Sequence[float], pct: float) -> float:
    """Nearest-rank percentile, which is exact for the small samples used here."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]
