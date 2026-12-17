from __future__ import annotations

from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration, read from environment variables prefixed with ``RAG_`` or a ``.env`` file."""

    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    # LLM: any OpenAI-compatible chat completions endpoint (OpenAI, Azure, HF router, vLLM, Ollama).
    llm_base_url: str = "https://router.huggingface.co/v1"
    llm_api_key: SecretStr = SecretStr("")
    llm_model: str = "Qwen/Qwen2.5-72B-Instruct"
    llm_temperature: float = 0.0
    llm_max_attempts: int = Field(
        4, ge=1, description="Attempts per LLM request; 429 and 5xx responses are retried with backoff"
    )
    llm_fallback_models: str = Field(
        "", description="Comma-separated models on the same endpoint, tried in order if the primary model errors"
    )

    # Qdrant: a server URL, or a local on-disk path when no URL is given.
    qdrant_url: str | None = None
    qdrant_api_key: SecretStr | None = None
    qdrant_path: str = "./qdrant_data"
    collection: str = "eu_ai_act"

    # Retrieval models (FastEmbed, run locally on CPU).
    dense_model: str = "BAAI/bge-small-en-v1.5"
    sparse_model: str = "Qdrant/bm25"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    # Retrieval behaviour.
    candidates: int = Field(30, ge=1, description="Hybrid-search candidates passed to the reranker")
    top_n: int = Field(6, ge=1, description="Chunks returned to the agent after reranking")
    max_searches: int = Field(3, ge=1, description="Search calls the agent may make per question")
    chunk_chars: int = Field(1500, ge=200)
    chunk_overlap: int = Field(200, ge=0)


@lru_cache
def get_settings() -> Settings:
    return Settings()
