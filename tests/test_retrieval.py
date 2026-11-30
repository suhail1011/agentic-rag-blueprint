from agentic_rag.embeddings import HashingDense, HashingSparse
from agentic_rag.retriever import Retriever
from agentic_rag.store import QdrantStore, make_client, point_id


def test_upsert_and_count(store, chunks):
    assert store.count() == len(chunks)


def test_reingest_is_idempotent(store, chunks):
    store.upsert(chunks)
    assert store.count() == len(chunks)


def test_point_ids_are_stable_uuids():
    assert point_id("a:b:0") == point_id("a:b:0")
    assert point_id("a:b:0") != point_id("a:b:1")


def test_hybrid_search_finds_keyword_match(store):
    hits = store.hybrid_search("administrative fines turnover", limit=4)
    assert hits[0].chunk.section.startswith("Article 4")


def test_hybrid_search_filters_by_doc(store):
    assert store.hybrid_search("fines", doc_ids=["other-doc"]) == []
    assert store.hybrid_search("fines", doc_ids=["example-reg"])


def test_reranker_reorders_and_truncates(retriever):
    hits = retriever.search("chatbot transparency informed")
    assert len(hits) <= 3
    assert hits[0].chunk.section.startswith("Article 3")
    assert hits == sorted(hits, key=lambda h: h.score, reverse=True)


def test_retriever_without_reranker(store):
    hits = Retriever(store=store, reranker=None, top_n=2).search("prohibited social scoring")
    assert len(hits) == 2


def test_empty_collection_returns_nothing():
    s = QdrantStore(make_client(None, ":memory:"), "empty", HashingDense(), HashingSparse())
    s.ensure_collection()
    assert Retriever(store=s).search("anything") == []


def test_recreate_collection(store):
    store.ensure_collection(recreate=True)
    assert store.count() == 0
