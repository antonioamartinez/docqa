"""HTTP layer. Thin by design: validation and wiring only, all logic lives in QAService."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, Request, Security
from fastapi.responses import JSONResponse

from docqa import __version__
from docqa.answer.base import GeneratorError
from docqa.config import Settings
from docqa.guards import API_KEY_HEADER, RateLimiter, check_api_key, client_address
from docqa.models import (
    Answer,
    AskRequest,
    DocumentInfo,
    Health,
    Hit,
    SearchRequest,
    SearchResponse,
)
from docqa.observability import logger
from docqa.service import QAService


def get_service(request: Request) -> QAService:
    service: QAService = request.app.state.service
    return service


ServiceDep = Annotated[QAService, Depends(get_service)]


def create_app(settings: Settings | None = None, *, service: QAService | None = None) -> FastAPI:
    """App factory. Tests inject a prebuilt service; production builds one from settings."""
    settings = settings or Settings()
    expected_key = settings.api_key.get_secret_value() if settings.api_key else None
    limiter = (
        RateLimiter(settings.rate_limit_per_minute) if settings.rate_limit_per_minute else None
    )

    async def require_api_key(supplied: Annotated[str | None, Security(API_KEY_HEADER)]) -> None:
        check_api_key(expected_key, supplied)

    async def rate_limit(request: Request) -> None:
        if limiter is not None:
            limiter.check(client_address(request))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.service = svc = service or QAService.from_settings(settings)
        logger.info(
            "service ready",
            extra={
                "documents": len(svc.documents),
                "chunks": len(svc.chunks),
                "retriever": svc.retriever.name,
                "generator": svc.generator.name,
            },
        )
        yield
        aclose = getattr(app.state.service.generator, "aclose", None)
        if aclose is not None:
            await aclose()

    app = FastAPI(
        title="docqa",
        version=__version__,
        summary="Grounded question answering with citations and an abstain path.",
        lifespan=lifespan,
    )

    @app.exception_handler(GeneratorError)
    async def generator_failed(_: Request, exc: GeneratorError) -> JSONResponse:
        return JSONResponse(status_code=502, content={"detail": str(exc)})

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception) -> JSONResponse:
        # Same JSON shape as every other error, and the traceback goes to the structured log
        # instead of a bare text 500.
        logger.error(
            "unhandled error",
            exc_info=exc,
            extra={"method": request.method, "path": request.url.path},
        )
        return JSONResponse(status_code=500, content={"detail": "internal server error"})

    # /health stays public so load balancers and the Docker health check can reach it.
    # Everything on `protected` needs the API key when one is configured.
    protected = APIRouter(dependencies=[Depends(require_api_key)])

    @app.get("/health")
    async def health(svc: ServiceDep) -> Health:
        return Health(
            status="ok",
            documents=len(svc.documents),
            chunks=len(svc.chunks),
            retriever=svc.retriever.name,
            generator=svc.generator.name,
        )

    @protected.get("/documents")
    async def documents(svc: ServiceDep) -> list[DocumentInfo]:
        counts: dict[str, int] = {}
        for chunk in svc.chunks:
            counts[chunk.doc_id] = counts.get(chunk.doc_id, 0) + 1
        return [
            DocumentInfo(id=d.id, title=d.title, chunks=counts.get(d.id, 0)) for d in svc.documents
        ]

    @protected.post("/search", dependencies=[Depends(rate_limit)])
    async def search(body: SearchRequest, svc: ServiceDep) -> SearchResponse:
        hits = await svc.search(body.query, body.k)
        return SearchResponse(
            query=body.query,
            retriever=svc.retriever.name,
            hits=[
                Hit(
                    chunk_id=h.chunk.id,
                    doc_id=h.chunk.doc_id,
                    title=h.chunk.title,
                    section=h.chunk.section,
                    score=round(h.score, 6),
                    text=h.chunk.text,
                )
                for h in hits
            ],
        )

    @protected.post("/ask", dependencies=[Depends(rate_limit)])
    async def ask(body: AskRequest, svc: ServiceDep) -> Answer:
        return await svc.ask(body.question, body.k)

    app.include_router(protected)
    return app
