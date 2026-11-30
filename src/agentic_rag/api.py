"""FastAPI service: POST /ask returns a cited answer; GET /health reports index status."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from .config import get_settings
from .observability import setup_tracing
from .pipeline import Pipeline, build_pipeline
from .schemas import RagResponse


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000, examples=["Which AI practices are prohibited?"])


class Health(BaseModel):
    status: str
    collection: str
    chunks: int


def get_pipeline(request: Request) -> Pipeline:
    return request.app.state.pipeline


PipelineDep = Annotated[Pipeline, Depends(get_pipeline)]


def create_app(pipeline_factory: Callable[[], Pipeline] | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        setup_tracing()
        app.state.pipeline = (pipeline_factory or (lambda: build_pipeline(get_settings())))()
        yield

    app = FastAPI(
        title="agentic-rag-blueprint",
        version="0.1.0",
        description="Agentic RAG with Pydantic AI and Qdrant",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=Health)
    def health(p: PipelineDep) -> Health:
        chunks = p.store.count()
        return Health(status="ok" if chunks else "empty-index", collection=p.store.collection, chunks=chunks)

    @app.post("/ask", response_model=RagResponse)
    async def ask(body: AskRequest, p: PipelineDep) -> RagResponse:
        if p.store.count() == 0:
            raise HTTPException(status_code=503, detail="The index is empty. Run `rag ingest-eu-ai-act` first.")
        return await p.ask(body.question)

    return app


app = create_app()
