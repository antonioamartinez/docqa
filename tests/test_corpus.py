import itertools

import pytest

from docqa.corpus import chunk_document, load_corpus
from docqa.models import Document
from tests.conftest import FIXTURE_CORPUS


def test_load_corpus_reads_supported_files_and_skips_notice():
    docs = load_corpus(FIXTURE_CORPUS)
    assert [d.id for d in docs] == ["bicycles", "kettles", "sourdough"]


def test_titles_come_from_markdown_heading_or_rst_header():
    titles = {d.id: d.title for d in load_corpus(FIXTURE_CORPUS)}
    assert titles == {
        "bicycles": "Bicycle Maintenance",
        "kettles": "Electric Kettles",
        "sourdough": "Sourdough Starter",
    }


def test_missing_directory_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_corpus(tmp_path / "nope")


def test_rst_drops_directive_markup_keeps_its_body_and_skips_copyright(chunks):
    sourdough = [c for c in chunks if c.doc_id == "sourdough"]
    text = " ".join(c.text for c in sourdough)
    assert {c.section for c in sourdough} == {"Feeding", "Storage"}
    assert ".. note::" not in text
    assert "Discard half the starter" in text
    assert "public domain" not in text


def test_chunks_never_cross_sections(chunks):
    tires = [c for c in chunks if c.section == "Tires"]
    assert tires
    assert all("chain" not in c.text.lower() for c in tires)


def _long_doc(sentences: int) -> Document:
    body = " ".join(
        f"Sentence number {i} talks about topic {i} in some detail." for i in range(sentences)
    )
    return Document(id="long", title="Long", path="long.md", text=f"# Long\n\n## Body\n\n{body}\n")


def test_chunks_respect_max_words():
    chunks = chunk_document(_long_doc(60), max_words=50, overlap_words=12)
    assert len(chunks) > 1
    assert all(len(c.text.split()) <= 50 for c in chunks)


def test_overlap_is_whole_sentences():
    chunks = chunk_document(_long_doc(60), max_words=50, overlap_words=12)
    for prev, nxt in itertools.pairwise(chunks):
        first_sentence = nxt.text.split(". ")[0] + "."
        assert first_sentence in prev.text
        assert first_sentence[0].isupper()


def test_chunk_ids_are_unique_and_ordered():
    chunks = chunk_document(_long_doc(60), max_words=50, overlap_words=0)
    assert [c.id for c in chunks] == [f"long#{i}" for i in range(len(chunks))]


def test_index_text_includes_title_and_section(chunks):
    descaling = next(c for c in chunks if c.section == "Descaling")
    assert descaling.index_text.startswith("Electric Kettles. Descaling.")
