from __future__ import annotations

from pydantic_ai.models import Model
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.settings import ModelSettings

from .config import Settings


def make_model(settings: Settings) -> Model:
    """Any OpenAI-compatible endpoint: OpenAI, Azure OpenAI, Gemini, Hugging Face router, vLLM, Ollama.

    If ``llm_fallback_models`` is set, wrap the models in a FallbackModel so an overloaded or rate-limited
    primary model (HTTP 429/503) does not fail the request.
    """
    provider = OpenAIProvider(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key.get_secret_value() or "not-needed",
    )
    model_settings = ModelSettings(temperature=settings.llm_temperature)
    names = [settings.llm_model] + [m.strip() for m in settings.llm_fallback_models.split(",") if m.strip()]
    models = [OpenAIChatModel(name, provider=provider, settings=model_settings) for name in names]
    return models[0] if len(models) == 1 else FallbackModel(*models)
