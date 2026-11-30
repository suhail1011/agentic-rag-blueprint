from __future__ import annotations

from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.settings import ModelSettings

from .config import Settings


def make_model(settings: Settings) -> OpenAIChatModel:
    """Any OpenAI-compatible endpoint: OpenAI, Azure OpenAI, Hugging Face router, vLLM, Ollama."""
    provider = OpenAIProvider(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key.get_secret_value() or "not-needed",
    )
    return OpenAIChatModel(
        settings.llm_model,
        provider=provider,
        settings=ModelSettings(temperature=settings.llm_temperature),
    )
