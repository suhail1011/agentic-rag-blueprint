"""Qdrant collection with named dense and sparse vectors, queried with Reciprocal Rank Fusion."""

from __future__ import annotations

import uuid
import warnings
from collections.abc import Iterable, Sequence

from qdrant_client import QdrantClient
from qdrant_client import models as qm

from .embeddings import DenseEmbedder, SparseEmbedder
from .schemas import Chunk, RetrievedChunk

DENSE = "dense"
SPARSE = "sparse"
_NAMESPACE = uuid.UUID("6f1c2b4e-8d3a-4c6b-9e2f-1a7d5c3b9e10")


def point_id(chunk_id: str) -> str:
    """Qdrant ids must be UUIDs or ints; derive a stable UUID from the chunk id so re-ingest upserts."""
    return str(uuid.uuid5(_NAMESPACE, chunk_id))


class QdrantStore:
    def __init__(
        self,
        client: QdrantClient,
        collection: str,
        dense: DenseEmbedder,
        sparse: SparseEmbedder,
    ) -> None:
        self.client = client
        self.collection = collection
        self.dense = dense
        self.sparse = sparse

    def ensure_collection(self, *, recreate: bool = False) -> None:
        exists = self.client.collection_exists(self.collection)
        if exists and recreate:
            self.client.delete_collection(self.collection)
            exists = False
        if not exists:
            self.client.create_collection(
                self.collection,
                vectors_config={DENSE: qm.VectorParams(size=self.dense.dim, distance=qm.Distance.COSINE)},
                sparse_vectors_config={SPARSE: qm.SparseVectorParams(modifier=qm.Modifier.IDF)},
            )
            with warnings.catch_warnings():
                # Embedded (local) Qdrant ignores payload indexes and warns; servers use them for filtering.
                warnings.simplefilter("ignore", UserWarning)
                self.client.create_payload_index(self.collection, "doc_id", qm.PayloadSchemaType.KEYWORD)

    def upsert(self, chunks: Sequence[Chunk], *, batch_size: int = 64) -> int:
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            texts = [c.text for c in batch]
            dense_vecs = self.dense.embed_documents(texts)
            sparse_vecs = self.sparse.embed_documents(texts)
            self.client.upsert(
                self.collection,
                points=[
                    qm.PointStruct(
                        id=point_id(c.id),
                        vector={
                            DENSE: d,
                            SPARSE: qm.SparseVector(indices=s.indices, values=s.values),
                        },
                        payload=c.model_dump(),
                    )
                    for c, d, s in zip(batch, dense_vecs, sparse_vecs, strict=True)
                ],
            )
        return len(chunks)

    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count

    def hybrid_search(
        self, query: str, *, limit: int = 30, doc_ids: Iterable[str] | None = None
    ) -> list[RetrievedChunk]:
        """Dense and BM25 candidates fused with RRF, so exact terms ("Article 50") and paraphrases both match."""
        flt = None
        if doc_ids:
            flt = qm.Filter(must=[qm.FieldCondition(key="doc_id", match=qm.MatchAny(any=list(doc_ids)))])
        sparse = self.sparse.embed_query(query)
        result = self.client.query_points(
            self.collection,
            prefetch=[
                qm.Prefetch(query=self.dense.embed_query(query), using=DENSE, limit=limit, filter=flt),
                qm.Prefetch(
                    query=qm.SparseVector(indices=sparse.indices, values=sparse.values),
                    using=SPARSE,
                    limit=limit,
                    filter=flt,
                ),
            ],
            query=qm.FusionQuery(fusion=qm.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )
        return [RetrievedChunk(chunk=Chunk.model_validate(p.payload), score=p.score) for p in result.points]


def make_client(url: str | None, path: str, api_key: str | None = None) -> QdrantClient:
    """Server when ``url`` is set; ':memory:' for tests; otherwise an embedded on-disk store."""
    if url:
        return QdrantClient(url=url, api_key=api_key)
    if path == ":memory:":
        return QdrantClient(":memory:")
    return QdrantClient(path=path)
