"""The saved index must rank exactly like a fresh one and must never be used when stale."""

from __future__ import annotations

import numpy as np
import pytest

from docqa.cli import main
from docqa.models import Chunk
from docqa.retrieval.bm25 import BM25Retriever
from docqa.retrieval.dense import DenseRetriever, LsaEmbedder
from docqa.retrieval.factory import build_retriever
from docqa.retrieval.hybrid import HybridRetriever
from docqa.retrieval.persist import IndexStore, fingerprint
from docqa.service import QAService

QUERIES = [
    "how often should I descale my kettle with vinegar",
    "what tire pressure for road bikes",
    "how do I feed a sourdough starter",
    "zeppelin",
]


def _same_hits(a, b):
    for query in QUERIES:
        left, right = a.search(query, 5), b.search(query, 5)
        assert [h.chunk.id for h in left] == [h.chunk.id for h in right], query
        assert [h.score for h in left] == pytest.approx([h.score for h in right]), query


@pytest.mark.parametrize("kind", ["bm25", "dense", "hybrid"])
def test_loaded_index_ranks_like_a_fresh_one(chunks, tmp_path, kind):
    fresh = build_retriever(kind, chunks, lsa_dim=8)
    build_retriever(kind, chunks, lsa_dim=8, store=IndexStore(tmp_path))
    store = IndexStore(tmp_path)
    loaded = build_retriever(kind, chunks, lsa_dim=8, store=store)
    assert {status for _, status in store.events} == {"loaded"}
    assert type(loaded) is type(fresh)
    _same_hits(fresh, loaded)


def test_second_start_does_not_rebuild(chunks, tmp_path, monkeypatch):
    first = IndexStore(tmp_path)
    build_retriever("hybrid", chunks, lsa_dim=8, store=first)
    assert first.events == [("bm25", "built"), ("dense-lsa", "built")]

    def refuse(*_args, **_kwargs):
        raise AssertionError("index was rebuilt instead of loaded")

    monkeypatch.setattr(LsaEmbedder, "fit", refuse)
    monkeypatch.setattr(BM25Retriever, "__init__", refuse)
    second = IndexStore(tmp_path)
    retriever = build_retriever("hybrid", chunks, lsa_dim=8, store=second)
    assert isinstance(retriever, HybridRetriever)
    assert second.events == [("bm25", "loaded"), ("dense-lsa", "loaded")]


def test_edited_chunk_invalidates_the_index(chunks, tmp_path):
    IndexStore(tmp_path).bm25(chunks)
    edited = [*chunks[:-1], chunks[-1].model_copy(update={"text": "zeppelin altitude records"})]
    store = IndexStore(tmp_path)
    retriever = store.bm25(edited)
    assert store.events == [("bm25", "built")]
    assert retriever.search("zeppelin", 1)[0].chunk.id == chunks[-1].id
    # The rebuilt file replaced the stale one, so the next start loads it.
    again = IndexStore(tmp_path)
    again.bm25(edited)
    assert again.events == [("bm25", "loaded")]


def test_added_or_removed_chunk_invalidates_the_index(chunks, tmp_path):
    IndexStore(tmp_path).dense(chunks, lsa_dim=8)
    extra = Chunk(id="new#0", doc_id="new", title="New", section="Intro", text="Fresh text.")
    for changed in ([*chunks, extra], chunks[1:]):
        store = IndexStore(tmp_path)
        store.dense(changed, lsa_dim=8)
        assert store.events == [("dense-lsa", "built")]


def test_changed_parameters_invalidate_only_their_component(chunks, tmp_path):
    build_retriever("hybrid", chunks, lsa_dim=8, store=IndexStore(tmp_path))
    store = IndexStore(tmp_path)
    build_retriever("hybrid", chunks, lsa_dim=6, store=store)
    assert store.events == [("bm25", "loaded"), ("dense-lsa", "built")]


def test_fingerprint_covers_chunk_fields_and_params(chunks):
    base = fingerprint(chunks, "bm25", {"k1": 1.5, "b": 0.75})
    assert base == fingerprint(list(chunks), "bm25", {"b": 0.75, "k1": 1.5})
    renamed = [chunks[0].model_copy(update={"section": "Other"}), *chunks[1:]]
    assert fingerprint(renamed, "bm25", {"k1": 1.5, "b": 0.75}) != base
    assert fingerprint(chunks, "bm25", {"k1": 1.2, "b": 0.75}) != base
    assert fingerprint(chunks, "dense-lsa", {"k1": 1.5, "b": 0.75}) != base


@pytest.mark.parametrize(
    "damage", ["truncate", "garbage", "wrong_shape", "wrong_columns", "no_components"]
)
def test_unreadable_or_inconsistent_file_is_rebuilt(chunks, tmp_path, damage):
    store = IndexStore(tmp_path)
    store.dense(chunks, lsa_dim=8)
    path = store.path("dense-lsa")
    if damage == "truncate":
        path.write_bytes(path.read_bytes()[:100])
    elif damage == "garbage":
        path.write_bytes(b"not an npz file")
    else:
        with np.load(path) as data:
            arrays = {name: data[name] for name in data.files}
        if damage == "wrong_shape":
            arrays["matrix"] = arrays["matrix"][:-1]
        elif damage == "no_components":
            arrays["components"] = arrays["components"][:0]
            arrays["matrix"] = arrays["matrix"][:, :0]
        else:
            arrays["matrix"] = arrays["matrix"][:, :-1]
        np.savez(path, **arrays)
    again = IndexStore(tmp_path)
    retriever = again.dense(chunks, lsa_dim=8)
    assert again.events == [("dense-lsa", "built")]
    _same_hits(DenseRetriever(chunks, LsaEmbedder(dim=8)), retriever)


@pytest.mark.parametrize(
    "damage",
    ["flat_postings", "unordered_offsets", "chunk_out_of_range", "zero_lengths", "zero_tf"],
)
def test_inconsistent_bm25_file_is_rebuilt(chunks, tmp_path, damage):
    store = IndexStore(tmp_path)
    store.bm25(chunks)
    path = store.path("bm25")
    with np.load(path) as data:
        arrays = {name: data[name] for name in data.files}
    if damage == "flat_postings":
        arrays["postings"] = arrays["postings"].ravel()
    elif damage == "unordered_offsets":
        arrays["offsets"][1], arrays["offsets"][2] = arrays["offsets"][2], arrays["offsets"][1]
    elif damage == "chunk_out_of_range":
        arrays["postings"][0, 0] = len(chunks)
    elif damage == "zero_lengths":
        arrays["lengths"][:] = 0
    else:
        arrays["postings"][0, 1] = 0
    np.savez(path, **arrays)
    again = IndexStore(tmp_path)
    retriever = again.bm25(chunks)
    assert again.events == [("bm25", "built")]
    _same_hits(BM25Retriever(chunks), retriever)


def test_saved_files_load_without_pickle(chunks, tmp_path):
    store = IndexStore(tmp_path)
    build_retriever("hybrid", chunks, lsa_dim=8, store=store)
    for component in ("bm25", "dense-lsa"):
        with np.load(store.path(component), allow_pickle=False) as data:
            assert "fingerprint" in data.files
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bm25.npz", "dense-lsa.npz"]


def test_bm25_array_round_trip_keeps_idf(chunks):
    original = BM25Retriever(chunks)
    restored = BM25Retriever.from_arrays(chunks, original.to_arrays())
    assert restored.idf == pytest.approx(original.idf)
    with pytest.raises(ValueError, match="does not match"):
        BM25Retriever.from_arrays(chunks[1:], original.to_arrays())


def test_service_uses_the_index_dir_setting(settings, fake_generator, tmp_path):
    configured = settings.model_copy(update={"index_dir": tmp_path / "index"})
    QAService.from_settings(configured, generator=fake_generator)
    assert sorted(p.name for p in (tmp_path / "index").iterdir()) == [
        "bm25.npz",
        "dense-lsa.npz",
    ]


def test_cli_index_builds_then_reports_up_to_date(monkeypatch, capsys, tmp_path, settings):
    monkeypatch.setenv("DOCQA_CORPUS_DIR", str(settings.corpus_dir))
    monkeypatch.setenv("DOCQA_CHUNK_WORDS", "40")
    monkeypatch.setenv("DOCQA_OVERLAP_WORDS", "10")
    monkeypatch.setenv("DOCQA_LSA_DIM", "8")
    target = tmp_path / "idx"
    assert main(["index", "--index-dir", str(target)]) == 0
    first = capsys.readouterr().out
    assert "bm25: built and saved to" in first
    assert "dense-lsa: built and saved to" in first
    assert main(["index", "--index-dir", str(target), "--retriever", "bm25"]) == 0
    second = capsys.readouterr().out
    assert "bm25: up to date, loaded from" in second
    assert "dense-lsa" not in second


def test_lsa_array_round_trip_checks_shapes(chunks):
    with pytest.raises(RuntimeError, match="before fit"):
        LsaEmbedder(dim=4).to_arrays()
    embedder = LsaEmbedder(dim=4)
    embedder.fit([c.index_text for c in chunks])
    arrays = embedder.to_arrays()
    restored = LsaEmbedder.from_arrays(arrays, dim=4)
    probe = ["kettle limescale", "bicycle chain"]
    assert restored.embed(probe) == pytest.approx(embedder.embed(probe))
    with pytest.raises(ValueError, match="inconsistent shapes"):
        LsaEmbedder.from_arrays({**arrays, "idf": arrays["idf"][:-1]}, dim=4)
    with pytest.raises(ValueError, match="no components"):
        LsaEmbedder.from_arrays({**arrays, "components": arrays["components"][:0]}, dim=4)
