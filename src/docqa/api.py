"""HTTP layer. Thin by design: validation and wiring only, all logic lives in QAService."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse

from docqa import __version__
from docqa.answer.base import GeneratorError
from docqa.config import Settings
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

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.service = svc = service or QAService.from_settings(settings or Settings())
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
    async def generator_failed(request: Request, exc: GeneratorError) -> JSONResponse:
        logger.warning("generator failed", extra={"path": request.url.path, "error": str(exc)})
        return JSONResponse(status_code=502, content={"detail": str(exc)})

    @app.get("/health")
    async def health(svc: ServiceDep) -> Health:
        return Health(
            status="ok",
            documents=len(svc.documents),
            chunks=len(svc.chunks),
            retriever=svc.retriever.name,
            generator=svc.generator.name,
        )

    @app.get("/documents")
    async def documents(svc: ServiceDep) -> list[DocumentInfo]:
        counts: dict[str, int] = {}
        for chunk in svc.chunks:
            counts[chunk.doc_id] = counts.get(chunk.doc_id, 0) + 1
        return [
            DocumentInfo(id=d.id, title=d.title, chunks=counts.get(d.id, 0)) for d in svc.documents
        ]

    @app.post("/search")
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

    @app.post("/ask")
    async def ask(body: AskRequest, svc: ServiceDep) -> Answer:
        return await svc.ask(body.question, body.k)

    return app
