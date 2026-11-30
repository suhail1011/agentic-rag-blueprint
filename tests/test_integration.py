"""End-to-end retrieval on the real EU AI Act with real FastEmbed models (no LLM needed).

Downloads ~150 MB of models and the regulation, so it only runs when RUN_INTEGRATION=1 (it does in CI).
"""

import os

import pytest

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(os.getenv("RUN_INTEGRATION") != "1", reason="set RUN_INTEGRATION=1 to run"),
]


@pytest.fixture(scope="module")
def real_retriever(tmp_path_factory):
    from agentic_rag.config import Settings
    from agentic_rag.embeddings import FastEmbedDense, FastEmbedReranker, FastEmbedSparse
    from agentic_rag.pipeline import ingest_eu_ai_act
    from agentic_rag.retriever import Retriever
    from agentic_rag.store import QdrantStore, make_client

    settings = Settings()
    store = QdrantStore(
        make_client(None, ":memory:"),
        "eu_ai_act",
        FastEmbedDense(settings.dense_model),
        FastEmbedSparse(settings.sparse_model),
    )
    cache = tmp_path_factory.mktemp("data") / "eu_ai_act.html"
    n = ingest_eu_ai_act(store, settings, cache)
    assert n > 300, f"expected the full regulation, got {n} chunks"
    return Retriever(store=store, reranker=FastEmbedReranker(settings.rerank_model), candidates=30, top_n=5)


@pytest.mark.parametrize(
    ("query", "expected_section"),
    [
        ("Which AI practices are prohibited?", "Article 5 "),
        ("transparency obligations when people interact with an AI chatbot", "Article 50 "),
        ("maximum administrative fines for infringements", "Article 99 "),
        ("AI literacy of staff", "Article 4 "),
        ("classification rules for high-risk AI systems", "Article 6 "),
    ],
)
def test_expected_article_in_top_results(real_retriever, query, expected_section):
    hits = real_retriever.search(query)
    sections = [h.chunk.section for h in hits]
    assert any(s.startswith(expected_section) for s in sections), sections
