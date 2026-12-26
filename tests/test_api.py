from collections.abc import AsyncIterator

import httpx
import pytest

from docqa.answer.base import GeneratorError
from docqa.api import create_app
from docqa.config import Settings
from docqa.service import QAService


@pytest.fixture
async def client(settings: Settings, service: QAService) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(settings, service=service)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c,
    ):
        yield c


async def test_health(client):
    body = (await client.get("/health")).json()
    assert body["status"] == "ok"
    assert body["documents"] == 3
    assert body["retriever"] == "hybrid"
    assert body["generator"] == "fake"


async def test_documents_lists_chunk_counts(client):
    docs = (await client.get("/documents")).json()
    assert {d["id"] for d in docs} == {"bicycles", "kettles", "sourdough"}
    assert all(d["chunks"] >= 1 for d in docs)


async def test_search_returns_ranked_hits(client):
    res = await client.post("/search", json={"query": "road tire pressure psi", "k": 2})
    assert res.status_code == 200
    hits = res.json()["hits"]
    assert len(hits) == 2
    assert hits[0]["doc_id"] == "bicycles"


async def test_ask_returns_answer_with_citations(client):
    res = await client.post("/ask", json={"question": "How often should I descale the kettle?"})
    assert res.status_code == 200
    body = res.json()
    assert body["citations"][0]["doc_id"] == "kettles"
    assert body["grounded"] is True


@pytest.mark.parametrize(
    "payload",
    [{"question": ""}, {"question": "x" * 501}, {"question": "ok", "k": 0}, {}],
)
async def test_ask_validates_input(client, payload):
    assert (await client.post("/ask", json=payload)).status_code == 422


async def test_provider_failure_maps_to_502(client, fake_generator, monkeypatch):
    async def boom(*_args, **_kwargs):
        raise GeneratorError("upstream down")

    monkeypatch.setattr(fake_generator, "generate", boom)
    res = await client.post("/ask", json={"question": "How often should I descale the kettle?"})
    assert res.status_code == 502
    assert res.json() == {"detail": "upstream down"}


async def test_openapi_schema_is_published(client):
    schema = (await client.get("/openapi.json")).json()
    assert {"/ask", "/search", "/health", "/documents"} <= set(schema["paths"])
