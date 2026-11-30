"""Embedding and reranking backends.

Production uses FastEmbed (ONNX, CPU): a dense model, BM25 sparse vectors and a cross-encoder reranker.
The ``Hashing*`` classes are deterministic, dependency-free stand-ins used in tests and offline demos.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class SparseVec:
    indices: list[int]
    values: list[float]


@runtime_checkable
class DenseEmbedder(Protocol):
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


@runtime_checkable
class SparseEmbedder(Protocol):
    def embed_documents(self, texts: Sequence[str]) -> list[SparseVec]: ...
    def embed_query(self, text: str) -> SparseVec: ...


@runtime_checkable
class Reranker(Protocol):
    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


# --------------------------------------------------------------------------- FastEmbed backends


class FastEmbedDense:
    def __init__(self, model_name: str) -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name)
        self.dim = len(next(iter(self._model.embed(["dimension probe"]))))

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.passage_embed(list(texts))]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()


class FastEmbedSparse:
    """BM25 term weights; Qdrant applies IDF at query time (``Modifier.IDF``)."""

    def __init__(self, model_name: str = "Qdrant/bm25") -> None:
        from fastembed import SparseTextEmbedding

        self._model = SparseTextEmbedding(model_name)

    @staticmethod
    def _convert(emb) -> SparseVec:  # type: ignore[no-untyped-def]
        return SparseVec(indices=emb.indices.tolist(), values=emb.values.tolist())

    def embed_documents(self, texts: Sequence[str]) -> list[SparseVec]:
        return [self._convert(e) for e in self._model.passage_embed(list(texts))]

    def embed_query(self, text: str) -> SparseVec:
        return self._convert(next(iter(self._model.query_embed(text))))


class FastEmbedReranker:
    def __init__(self, model_name: str) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model_name)

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return [float(s) for s in self._model.rerank(query, list(texts))]


# --------------------------------------------------------------------------- offline stand-ins

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "with",
    ]
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


def _bucket(token: str, size: int) -> int:
    return int.from_bytes(hashlib.blake2b(token.encode(), digest_size=8).digest(), "big") % size


class HashingDense:
    """Bag-of-words hashed into a fixed-size, L2-normalised vector."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for tok in tokenize(text):
            v[_bucket(tok, self.dim)] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class HashingSparse:
    """Term frequencies over hashed token ids, shaped like BM25 input for Qdrant's IDF modifier."""

    def __init__(self, vocab: int = 2**20) -> None:
        self.vocab = vocab

    def _vec(self, text: str) -> SparseVec:
        counts = Counter(_bucket(t, self.vocab) for t in tokenize(text))
        items = sorted(counts.items())
        return SparseVec(indices=[i for i, _ in items], values=[float(c) for _, c in items])

    def embed_documents(self, texts: Sequence[str]) -> list[SparseVec]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> SparseVec:
        return self._vec(text)


class OverlapReranker:
    """Scores by query-term overlap; good enough to make reranking testable."""

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        q = set(tokenize(query))
        if not q:
            return [0.0 for _ in texts]
        return [len(q & set(tokenize(t))) / len(q) for t in texts]
