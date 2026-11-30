"""Wire settings into concrete components. The only place that knows which backends are used."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pydantic_ai import Agent

from .agent import Deps, answer_question, build_agent
from .chunking import chunk_sections
from .config import Settings
from .embeddings import FastEmbedDense, FastEmbedReranker, FastEmbedSparse
from .ingest import eu_ai_act, files
from .llm import make_model
from .retriever import Retriever
from .schemas import Answer, RagResponse
from .store import QdrantStore, make_client


@dataclass
class Pipeline:
    settings: Settings
    store: QdrantStore
    retriever: Retriever
    agent: Agent[Deps, Answer]

    async def ask(self, question: str) -> RagResponse:
        return await answer_question(
            question, agent=self.agent, retriever=self.retriever, max_searches=self.settings.max_searches
        )


def build_store(settings: Settings) -> QdrantStore:
    client = make_client(
        settings.qdrant_url,
        settings.qdrant_path,
        settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None,
    )
    return QdrantStore(
        client, settings.collection, FastEmbedDense(settings.dense_model), FastEmbedSparse(settings.sparse_model)
    )


def build_pipeline(settings: Settings) -> Pipeline:
    store = build_store(settings)
    store.ensure_collection()
    retriever = Retriever(
        store=store,
        reranker=FastEmbedReranker(settings.rerank_model),
        candidates=settings.candidates,
        top_n=settings.top_n,
    )
    return Pipeline(settings=settings, store=store, retriever=retriever, agent=build_agent(make_model(settings)))


def ingest_eu_ai_act(store: QdrantStore, settings: Settings, cache: Path | None = None) -> int:
    sections = eu_ai_act.load_sections(cache)
    chunks = chunk_sections(
        sections,
        doc_id=eu_ai_act.DOC_ID,
        title=eu_ai_act.TITLE,
        source_url=eu_ai_act.SOURCE_URL,
        max_chars=settings.chunk_chars,
        overlap=settings.chunk_overlap,
    )
    store.ensure_collection()
    return store.upsert(chunks)


def ingest_folder(store: QdrantStore, settings: Settings, folder: Path) -> int:
    store.ensure_collection()
    total = 0
    for doc_id, title, sections in files.load_folder(folder):
        chunks = chunk_sections(
            sections, doc_id=doc_id, title=title, max_chars=settings.chunk_chars, overlap=settings.chunk_overlap
        )
        total += store.upsert(chunks)
    return total
