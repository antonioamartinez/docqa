from collections.abc import Sequence

import pytest

from docqa.answer.base import NO_ANSWER, Draft, Passage
from docqa.service import QAService
from tests.conftest import FakeGenerator


async def test_answers_with_resolved_citations(service, fake_generator):
    answer = await service.ask("How often should I descale the kettle?")
    assert not answer.abstained
    assert answer.grounded
    assert answer.citations[0].marker == 1
    assert answer.citations[0].doc_id == "kettles"
    assert len(fake_generator.calls) == 1


async def test_abstains_before_calling_generator_when_question_is_off_topic(
    service, fake_generator
):
    answer = await service.ask("What is the airspeed of an unladen zeppelin?")
    assert answer.abstained
    assert answer.answer == NO_ANSWER
    assert answer.coverage < service.abstain_threshold
    assert fake_generator.calls == []


async def test_invented_citation_is_dropped_and_marks_answer_ungrounded(settings):
    svc = QAService.from_settings(settings, generator=FakeGenerator("Monthly. [1] Also [9]."))
    answer = await svc.ask("How often should I descale the kettle?")
    assert [c.marker for c in answer.citations] == [1]
    assert answer.dropped_citations == [9]
    assert not answer.grounded


async def test_answer_without_citations_is_not_grounded(settings):
    svc = QAService.from_settings(settings, generator=FakeGenerator("Monthly, probably."))
    answer = await svc.ask("How often should I descale the kettle?")
    assert not answer.abstained
    assert not answer.grounded


@pytest.mark.parametrize(
    "text",
    [
        "Descale monthly [1]. Vinegar works too.",
        "Descale monthly. [1] Vinegar works too.",
        "Vinegar works too. Descale monthly [1].",
    ],
)
async def test_one_cited_sentence_does_not_ground_the_rest(settings, text):
    svc = QAService.from_settings(settings, generator=FakeGenerator(text))
    answer = await svc.ask("How often should I descale the kettle?")
    assert [c.marker for c in answer.citations] == [1]
    assert not answer.grounded


@pytest.mark.parametrize(
    "text",
    [
        "Descale monthly [1]. Use vinegar [2].",
        "Descale monthly. [1] Use vinegar. [1][2]",
    ],
)
async def test_markers_before_or_after_the_full_stop_both_count(settings, text):
    svc = QAService.from_settings(settings, generator=FakeGenerator(text))
    answer = await svc.ask("How often should I descale the kettle?")
    assert answer.grounded


class TruncatedGenerator:
    name = "truncated"

    async def generate(self, question: str, passages: Sequence[Passage]) -> Draft:
        return Draft(text="Descale monthly [1]. Use white vinegar [1].", truncated=True)


async def test_truncated_answer_is_flagged_and_not_grounded(settings):
    # Every sentence that survived the cut is cited, so only the truncated flag can tell
    # the client that the answer is incomplete.
    svc = QAService.from_settings(settings, generator=TruncatedGenerator())
    answer = await svc.ask("How often should I descale the kettle?")
    assert answer.truncated
    assert not answer.grounded
    assert not answer.abstained
    assert answer.answer == "Descale monthly [1]. Use white vinegar [1]."


async def test_complete_answer_is_not_truncated(service):
    answer = await service.ask("How often should I descale the kettle?")
    assert not answer.truncated
    assert answer.grounded


async def test_generator_abstention_is_respected(settings):
    svc = QAService.from_settings(settings, generator=FakeGenerator(NO_ANSWER, abstained=True))
    answer = await svc.ask("How often should I descale the kettle?")
    assert answer.abstained
    assert answer.citations == []


async def test_k_limits_passages_sent_to_generator(service, fake_generator):
    await service.ask("kettle descale vinegar", k=2)
    _, passages = fake_generator.calls[0]
    assert [p.number for p in passages] == [1, 2]


def test_empty_corpus_is_rejected(tmp_path, settings):
    (tmp_path / "empty.md").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="no indexable text"):
        QAService.from_settings(settings.model_copy(update={"corpus_dir": tmp_path}))
