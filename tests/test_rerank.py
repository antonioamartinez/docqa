import json
from collections.abc import Iterable, Sequence

import pytest

from docqa.cli import main
from docqa.config import Settings
from docqa.models import Chunk, ScoredChunk
from docqa.retrieval.bm25 import BM25Retriever
from docqa.retrieval.factory import build_reranker, build_retriever, with_reranker
from docqa.retrieval.rerank import CrossEncoderReranker, RerankingRetriever
from docqa.service import QAService
from tests.conftest import FIXTURE_CORPUS, FakeGenerator


class KeywordReranker:
    """Scores a passage by how often it mentions `word`. Records every call."""

    name = "keyword"

    def __init__(self, word: str) -> None:
        self.word = word
        self.calls: list[tuple[str, list[str]]] = []

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        self.calls.append((query, list(passages)))
        return [float(p.lower().count(self.word)) for p in passages]


class SpyRetriever:
    name = "spy"

    def __init__(self, hits: list[ScoredChunk]) -> None:
        self.hits = hits
        self.requested: list[int] = []

    @property
    def chunks(self) -> Sequence[Chunk]:
        return [h.chunk for h in self.hits]

    def search(self, query: str, k: int) -> list[ScoredChunk]:
        self.requested.append(k)
        return self.hits[:k]


def _hit(cid: str, text: str, score: float) -> ScoredChunk:
    return ScoredChunk(
        chunk=Chunk(id=cid, doc_id=cid, title="t", section="s", text=text), score=score
    )


def test_reranker_reorders_first_stage_candidates(chunks):
    base = build_retriever("hybrid", chunks, lsa_dim=8)
    query = "what tire pressure for road bikes"
    assert base.search(query, 1)[0].chunk.doc_id == "bicycles"

    reranked = RerankingRetriever(base, KeywordReranker("kettle"), candidates=50)
    hits = reranked.search(query, 3)
    assert hits[0].chunk.doc_id == "kettles"
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_pool_size_k_and_reranker_scores():
    spy = SpyRetriever([_hit("a", "x", 3), _hit("b", "kettle kettle", 2), _hit("c", "kettle", 1)])
    retriever = RerankingRetriever(spy, KeywordReranker("kettle"), candidates=20)
    hits = retriever.search("q", 2)
    assert spy.requested == [20]
    assert [h.chunk.id for h in hits] == ["b", "c"]
    assert [h.score for h in hits] == [2.0, 1.0]

    retriever.search("q", 30)
    assert spy.requested[-1] == 30  # never fetch fewer candidates than asked for


def test_ties_keep_first_stage_order():
    spy = SpyRetriever([_hit("a", "x", 3), _hit("b", "y", 2), _hit("c", "z", 1)])
    hits = RerankingRetriever(spy, KeywordReranker("kettle"), candidates=3).search("q", 3)
    assert [h.chunk.id for h in hits] == ["a", "b", "c"]


def test_empty_first_stage_skips_the_reranker(chunks):
    reranker = KeywordReranker("kettle")
    retriever = RerankingRetriever(BM25Retriever(chunks), reranker)
    assert retriever.search("zeppelin", 5) == []
    assert reranker.calls == []


def test_reranker_sees_title_and_section(chunks):
    reranker = KeywordReranker("kettle")
    RerankingRetriever(BM25Retriever(chunks), reranker, candidates=2).search("descale kettle", 1)
    passages = reranker.calls[0][1]
    assert len(passages) == 2
    assert all(p.count(".") >= 2 for p in passages)  # "title. section. text"


def test_reranking_retriever_metadata(chunks):
    base = BM25Retriever(chunks)
    retriever = RerankingRetriever(base, KeywordReranker("x"))
    assert retriever.name == "bm25+rerank"
    assert retriever.chunks == base.chunks
    with pytest.raises(ValueError, match="candidates"):
        RerankingRetriever(base, KeywordReranker("x"), candidates=0)


class FakeEncoder:
    """Stands in for fastembed's TextCrossEncoder."""

    def __init__(self, scores: list[float]) -> None:
        self.scores = scores
        self.calls: list[tuple[str, list[str], int]] = []

    def rerank(self, query: str, documents: Iterable[str], batch_size: int = 64) -> Iterable[float]:
        self.calls.append((query, list(documents), batch_size))
        return iter(self.scores)


def test_cross_encoder_adapter_passes_query_and_passages():
    encoder = FakeEncoder([0.5, -1.0])
    reranker = CrossEncoderReranker(batch_size=8, encoder=encoder)
    assert reranker.score("q", ["one", "two"]) == [0.5, -1.0]
    assert encoder.calls == [("q", ["one", "two"], 8)]


def test_cross_encoder_adapter_edge_cases():
    encoder = FakeEncoder([1.0])
    reranker = CrossEncoderReranker(encoder=encoder)
    assert reranker.score("q", []) == []
    assert encoder.calls == []
    with pytest.raises(RuntimeError, match="1 scores for 2"):
        reranker.score("q", ["a", "b"])


def test_build_reranker_follows_settings(tmp_path):
    assert build_reranker(Settings()) is None
    reranker = build_reranker(
        Settings(reranker="cross-encoder", rerank_model="org/model", rerank_cache_dir=tmp_path)
    )
    assert isinstance(reranker, CrossEncoderReranker)
    assert reranker.model == "org/model"
    assert reranker.cache_dir == tmp_path


def test_with_reranker_is_a_no_op_without_one(chunks):
    base = BM25Retriever(chunks)
    assert with_reranker(base, None) is base
    wrapped = with_reranker(base, KeywordReranker("x"), candidates=7)
    assert isinstance(wrapped, RerankingRetriever)
    assert wrapped.candidates == 7


async def test_service_uses_the_reranker(settings):
    service = QAService.from_settings(
        settings, generator=FakeGenerator(), reranker=KeywordReranker("kettle")
    )
    assert service.retriever.name == "hybrid+rerank"
    answer = await service.ask("How often should I descale the kettle?")
    assert answer.retriever == "hybrid+rerank"
    assert answer.citations[0].doc_id == "kettles"


@pytest.fixture
def cases_file(tmp_path):
    lines = [
        {
            "id": "k",
            "question": "How often should I descale the kettle?",
            "relevant_docs": ["kettles"],
        },
        {"id": "z", "question": "What is the airspeed of a zeppelin?", "answerable": False},
    ]
    path = tmp_path / "cases.jsonl"
    path.write_text("\n".join(json.dumps(line) for line in lines), encoding="utf-8")
    return path


@pytest.fixture
def fake_cli_reranker(monkeypatch):
    import docqa.retrieval.factory as factory

    monkeypatch.setattr(factory, "build_reranker", lambda settings: KeywordReranker("kettle"))
    monkeypatch.setenv("DOCQA_CORPUS_DIR", str(FIXTURE_CORPUS))
    monkeypatch.setenv("DOCQA_CHUNK_WORDS", "40")
    monkeypatch.setenv("DOCQA_OVERLAP_WORDS", "10")
    monkeypatch.setenv("DOCQA_LSA_DIM", "8")


@pytest.mark.usefixtures("fake_cli_reranker")
def test_cli_eval_compares_with_and_without_reranking(cases_file, capsys):
    assert (
        main(["eval", "--cases", str(cases_file), "--retriever", "bm25", "--rerank", "both"]) == 0
    )
    out = capsys.readouterr().out
    assert "| bm25 | extractive |" in out
    assert "| bm25+rerank | extractive |" in out


@pytest.mark.usefixtures("fake_cli_reranker")
def test_cli_gate_checks_the_reranked_pipeline_when_enabled(
    cases_file, monkeypatch, capsys, tmp_path
):
    monkeypatch.setenv("DOCQA_RERANKER", "cross-encoder")
    thresholds = tmp_path / "t.json"
    thresholds.write_text('{"recall_at_k": 0.5}', encoding="utf-8")
    args = ["eval", "--cases", str(cases_file), "--thresholds", str(thresholds), "--gate"]
    assert main([*args, "--retriever", "hybrid"]) == 0
    out = capsys.readouterr().out
    assert "| hybrid |" not in out  # DOCQA_RERANKER turns reranking on by default
    assert "gate passed for retriever=hybrid+rerank" in out


def test_choose_threshold_picks_the_widest_clean_gap():
    from docqa.eval.calibrate import choose_threshold

    best = choose_threshold([-5.0, -4.0, 2.0, 6.0], [False, False, True, True])
    assert best.value == pytest.approx(-1.0)
    assert best.accuracy == 1.0


def test_choose_threshold_handles_overlap_and_bad_input():
    from docqa.eval.calibrate import choose_threshold

    best = choose_threshold([1.0, 2.0, 3.0, 4.0], [False, True, False, True])
    assert best.accuracy == 0.75
    assert choose_threshold([1.0], [True]).value < 1.0  # answer everything
    with pytest.raises(ValueError, match="one label"):
        choose_threshold([1.0], [])


def test_accuracy_at_answers_at_or_above_the_cut():
    from docqa.eval.calibrate import accuracy_at

    assert accuracy_at(0.0, [-1.0, 0.0, 1.0], [False, True, True]) == 1.0
    assert accuracy_at(2.0, [-1.0, 0.0, 1.0], [False, True, True]) == pytest.approx(0.3333)


@pytest.fixture
def calibration_points(monkeypatch):
    import docqa.eval.calibrate as calibrate
    from docqa.eval.calibrate import CalibrationPoint

    points = [
        CalibrationPoint(id="a", answerable=True, relevance=4.0, coverage=0.9),
        CalibrationPoint(id="b", answerable=True, relevance=2.0, coverage=0.4),
        CalibrationPoint(id="c", answerable=False, relevance=-3.0, coverage=0.6),
        CalibrationPoint(id="d", answerable=False, relevance=-5.0, coverage=0.2),
    ]

    async def fake_collect(service, cases):
        return points

    monkeypatch.setattr(calibrate, "collect", fake_collect)


@pytest.mark.usefixtures("fake_cli_reranker", "calibration_points")
@pytest.mark.parametrize(("configured", "code"), [("0.5", 0), ("3.0", 1), ("-4.0", 1)])
def test_calibrate_check_fails_when_the_configured_threshold_has_drifted(
    cases_file, monkeypatch, capsys, configured, code
):
    monkeypatch.setenv("DOCQA_RERANK_THRESHOLD", configured)
    assert main(["calibrate", "--cases", str(cases_file), "--check"]) == code
    if code:
        assert "drift" in capsys.readouterr().err


@pytest.mark.usefixtures("fake_cli_reranker", "calibration_points")
def test_calibrate_without_check_only_reports(cases_file, monkeypatch):
    monkeypatch.setenv("DOCQA_RERANK_THRESHOLD", "3.0")
    assert main(["calibrate", "--cases", str(cases_file)]) == 0


async def test_relevance_threshold_decides_when_reranking(settings):
    question = "How often should I descale the kettle?"
    reranker = KeywordReranker("kettle")
    service = QAService.from_settings(settings, generator=FakeGenerator(), reranker=reranker)

    service.relevance_threshold = 1.0
    answer = await service.ask(question)
    assert not answer.abstained
    assert answer.relevance is not None
    assert answer.relevance >= 1.0

    service.relevance_threshold = 100.0
    assert (await service.ask(question)).abstained

    # A high reranker score answers even a question the word check would refuse.
    service.relevance_threshold = 1.0
    answer = await service.ask("When do I clean the boiling vessel?")
    assert answer.coverage < service.abstain_threshold
    assert answer.relevance is not None
    assert answer.relevance >= 1.0
    assert not answer.abstained


async def test_without_reranking_the_word_check_still_decides(service):
    service.relevance_threshold = -100.0  # ignored: scores are not reranker scores
    answer = await service.ask("What is the airspeed of a zeppelin?")
    assert answer.relevance is None
    assert answer.abstained


@pytest.mark.usefixtures("fake_cli_reranker")
def test_cli_calibrate_prints_a_threshold(cases_file, capsys):
    assert main(["calibrate", "--cases", str(cases_file)]) == 0
    out = capsys.readouterr().out
    assert "| k | True |" in out
    assert "DOCQA_RERANK_THRESHOLD=" in out


async def test_calibrate_requires_reranking(service):
    from docqa.eval.calibrate import collect

    with pytest.raises(ValueError, match="reranking"):
        await collect(service, [])
