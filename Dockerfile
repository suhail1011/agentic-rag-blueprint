FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1 FASTEMBED_CACHE_PATH=/models

WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
RUN uv sync --frozen --no-dev --extra observability

# Bake the embedding and reranking models into the image so containers start without downloads.
RUN uv run python -c "from agentic_rag.config import Settings as S; \
from agentic_rag.embeddings import FastEmbedDense, FastEmbedSparse, FastEmbedReranker; \
s = S(); FastEmbedDense(s.dense_model); FastEmbedSparse(s.sparse_model); FastEmbedReranker(s.rerank_model)"

EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uv", "run", "--no-sync", "uvicorn", "agentic_rag.api:app", "--host", "0.0.0.0", "--port", "8000"]
