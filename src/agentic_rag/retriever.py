from __future__ import annotations

from dataclasses import dataclass

from .embeddings import Reranker
from .schemas import RetrievedChunk
from .store import QdrantStore


@dataclass
class Retriever:
    """Two-stage retrieval: wide hybrid recall from Qdrant, then cross-encoder precision."""

    store: QdrantStore
    reranker: Reranker | None = None
    candidates: int = 30
    top_n: int = 6

    def search(self, query: str) -> list[RetrievedChunk]:
        hits = self.store.hybrid_search(query, limit=self.candidates)
        if not hits:
            return []
        if self.reranker is None:
            return hits[: self.top_n]
        scores = self.reranker.score(query, [h.chunk.text for h in hits])
        reranked = sorted(
            (RetrievedChunk(chunk=h.chunk, score=s) for h, s in zip(hits, scores, strict=True)),
            key=lambda r: r.score,
            reverse=True,
        )
        return reranked[: self.top_n]
