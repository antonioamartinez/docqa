import numpy as np
import pytest

from docqa.models import Chunk, ScoredChunk
from docqa.retrieval.bm25 import BM25Retriever
from docqa.retrieval.dense import DenseRetriever, LsaEmbedder
from docqa.retrieval.factory import build_retriever
from docqa.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion
from docqa.retrieval.stats import TermStats


@pytest.mark.parametrize("kind", ["bm25", "dense", "hybrid"])
@pytest.mark.parametrize(
    ("query", "expected_doc"),
    [
        ("how often should I descale my kettle with vinegar", "kettles"),
        ("what tire pressure for road bikes", "bicycles"),
        ("how do I feed a sourdough starter", "sourdough"),
    ],
)
def test_each_retriever_finds_the_right_document(chunks, kind, query, expected_doc):
    retriever = build_retriever(kind, chunks, lsa_dim=8)
    hits = retriever.search(query, 3)
    assert hits[0].chunk.doc_id == expected_doc


def test_bm25_scores_are_descending_and_k_is_respected(chunks):
    hits = BM25Retriever(chunks).search("chain tire", 2)
    assert len(hits) == 2
    assert hits[0].score >= hits[1].score


def test_bm25_returns_nothing_for_unknown_terms(chunks):
    assert BM25Retriever(chunks).search("zeppelin", 5) == []


def test_lsa_embeddings_are_unit_length(chunks):
    emb = LsaEmbedder(dim=4)
    emb.fit([c.index_text for c in chunks])
    vectors = emb.embed(["kettle limescale", "bicycle chain"])
    assert vectors.shape == (2, 4)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0)


def test_lsa_embed_before_fit_fails():
    with pytest.raises(RuntimeError):
        LsaEmbedder().embed(["anything"])


def test_dense_returns_nothing_for_out_of_vocabulary_query(chunks):
    assert DenseRetriever(chunks, LsaEmbedder(dim=4)).search("zeppelin", 3) == []


def _chunk(cid: str) -> Chunk:
    return Chunk(id=cid, doc_id=cid, title="t", section="s", text=cid)


def test_rrf_rewards_agreement_between_rankers():
    a, b, c = _chunk("a"), _chunk("b"), _chunk("c")
    lexical = [ScoredChunk(chunk=a, score=9), ScoredChunk(chunk=b, score=5)]
    dense = [ScoredChunk(chunk=b, score=0.9), ScoredChunk(chunk=c, score=0.8)]
    fused = reciprocal_rank_fusion([lexical, dense], k=60)
    assert [h.chunk.id for h in fused] == ["b", "a", "c"]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)


def test_hybrid_requires_a_retriever():
    with pytest.raises(ValueError, match="at least one"):
        HybridRetriever([])


def test_coverage_weights_rare_terms(chunks):
    stats = TermStats(chunks)
    text = "Descale the kettle monthly with white vinegar."
    assert stats.coverage("descale kettle vinegar", text) == pytest.approx(1.0)
    assert stats.coverage("kettle zeppelin", text) < 0.5
    assert stats.coverage("the and of", text) == 0.0
