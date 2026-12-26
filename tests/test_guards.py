"""API key, rate limit and error bodies on the HTTP API."""

from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
import pytest
from fastapi import FastAPI, HTTPException
from pydantic import ValidationError

from docqa.api import create_app
from docqa.config import Settings
from docqa.guards import RateLimiter
from docqa.service import QAService

KEY = "test-only-key"
# Routes that stay reachable without a key. Anything else added to the app must need one.
PUBLIC = {"/health"}
ASK = {"question": "How often should I descale the kettle?"}


def _app(service: QAService, **settings: object) -> FastAPI:
    return create_app(Settings.model_validate(settings), service=service)


async def _client(app: FastAPI, **kwargs: object) -> AsyncIterator[httpx.AsyncClient]:
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, **kwargs),  # type: ignore[arg-type]
            base_url="http://test",
        ) as c,
    ):
        yield c


@pytest.fixture
async def locked(service: QAService) -> AsyncIterator[tuple[FastAPI, httpx.AsyncClient]]:
    app = _app(service, api_key=KEY)
    async for c in _client(app):
        yield app, c


def _routes(app: FastAPI) -> list[tuple[str, str]]:
    """Every documented route, read from the OpenAPI schema so included routers count too."""
    return [
        (method.upper(), path)
        for path, operations in app.openapi()["paths"].items()
        for method in operations
    ]


async def test_every_route_but_health_needs_the_key(locked):
    app, client = locked
    routes = _routes(app)
    assert {path for _, path in routes} >= {"/health", "/documents", "/search", "/ask"}
    for method, path in routes:
        if path in PUBLIC:
            continue
        for headers in ({}, {"X-API-Key": "wrong"}):
            res = await client.request(method, path, headers=headers)
            assert res.status_code == 401, (method, path, headers)
            assert res.json() == {"detail": "missing or invalid API key"}


async def test_public_routes_answer_without_the_key(locked):
    app, client = locked
    for method, path in _routes(app):
        if path in PUBLIC:
            assert (await client.request(method, path)).status_code == 200


async def test_the_right_key_is_accepted(locked):
    _, client = locked
    headers = {"X-API-Key": KEY}
    assert (await client.get("/documents", headers=headers)).status_code == 200
    assert (await client.post("/ask", json=ASK, headers=headers)).status_code == 200


async def test_without_a_configured_key_routes_stay_open(service):
    async for client in _client(_app(service)):
        assert (await client.post("/ask", json=ASK)).status_code == 200


@pytest.mark.parametrize("blank", ["", "   "])
def test_a_blank_api_key_is_refused_instead_of_turning_auth_off(blank, monkeypatch):
    monkeypatch.setenv("DOCQA_API_KEY", blank)
    with pytest.raises(ValidationError, match="api_key is blank"):
        Settings(_env_file=None)


async def test_rate_limit_returns_429_with_retry_after(service, fake_generator):
    async for client in _client(_app(service, rate_limit_per_minute=2)):
        assert (await client.post("/ask", json=ASK)).status_code == 200
        assert (await client.post("/search", json={"query": "kettle"})).status_code == 200
        res = await client.post("/ask", json=ASK)
        assert res.status_code == 429
        assert res.json() == {"detail": "rate limit exceeded"}
        assert int(res.headers["Retry-After"]) >= 1
        # The refused request never reached the generator, and /health is not limited.
        assert len(fake_generator.calls) == 1
        assert (await client.get("/health")).status_code == 200


def test_rate_limiter_window_rolls_per_client():
    now = [0.0]
    limiter = RateLimiter(2, window_s=60, clock=lambda: now[0])
    limiter.check("a")
    limiter.check("a")
    limiter.check("b")
    with pytest.raises(HTTPException) as refused:
        limiter.check("a")
    assert refused.value.status_code == 429
    now[0] = 60.5
    limiter.check("a")


def test_rate_limiter_forgets_idle_clients():
    now = [0.0]
    limiter = RateLimiter(1, window_s=60, clock=lambda: now[0], max_clients=2)
    limiter.check("a")
    limiter.check("b")
    now[0] = 61.0
    limiter.check("c")
    assert set(limiter._hits) == {"c"}


async def test_errors_share_one_json_shape(service, fake_generator, monkeypatch, caplog):
    async def crash(*_args, **_kwargs):
        raise RuntimeError("bug")

    monkeypatch.setattr(fake_generator, "generate", crash)
    async for client in _client(_app(service), raise_app_exceptions=False):
        missing = await client.get("/nope")
        assert (missing.status_code, missing.json()) == (404, {"detail": "Not Found"})
        wrong_method = await client.get("/ask")
        assert wrong_method.status_code == 405
        assert "detail" in wrong_method.json()
        crashed = await client.post("/ask", json=ASK)
        assert crashed.status_code == 500
        assert crashed.headers["content-type"] == "application/json"
        assert crashed.json() == {"detail": "internal server error"}
    logged = [r for r in caplog.records if r.getMessage() == "unhandled error"]
    assert logged
    assert logged[0].exc_info is not None
    assert logged[0].path == "/ask"
