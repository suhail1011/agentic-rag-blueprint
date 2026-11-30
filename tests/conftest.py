from __future__ import annotations

import os

import pytest

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

from agentic_rag.chunking import chunk_sections  # noqa: E402
from agentic_rag.embeddings import HashingDense, HashingSparse, OverlapReranker  # noqa: E402
from agentic_rag.retriever import Retriever  # noqa: E402
from agentic_rag.store import QdrantStore, make_client  # noqa: E402

# A small fictional regulation, so tests never depend on downloaded data.
SECTIONS = [
    (
        "Article 1 - Subject matter",
        "This Regulation lays down rules for automated decision systems placed on the market.",
    ),
    (
        "Article 2 - Prohibited practices",
        "The following practices shall be prohibited: systems that manipulate persons through subliminal "
        "techniques; social scoring of natural persons by public authorities.",
    ),
    (
        "Article 3 - Transparency obligations",
        "Providers shall ensure that persons are informed when they interact with a chatbot, unless this is "
        "obvious from the context.",
    ),
    (
        "Article 4 - Penalties",
        "Infringements of Article 2 shall be subject to administrative fines of up to 10 000 000 EUR or "
        "4 % of total worldwide annual turnover, whichever is higher.",
    ),
]


@pytest.fixture
def chunks():
    return chunk_sections(SECTIONS, doc_id="example-reg", title="Example Regulation", source_url="https://x")


@pytest.fixture
def store(chunks):
    s = QdrantStore(make_client(None, ":memory:"), "test", HashingDense(), HashingSparse())
    s.ensure_collection()
    s.upsert(chunks)
    return s


@pytest.fixture
def retriever(store):
    return Retriever(store=store, reranker=OverlapReranker(), candidates=10, top_n=3)
