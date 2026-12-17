from __future__ import annotations

import httpx2
from pydantic_ai.models import Model
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.retries import AsyncHTTPX2TenacityTransport, RetryConfig, wait_retry_after
from pydantic_ai.settings import ModelSettings
from tenacity import retry_if_exception_type, stop_after_attempt

from .config import Settings

RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})


def raise_for_retryable_status(response: httpx2.Response) -> None:
    """Turn rate-limit and transient server errors into exceptions the retry policy acts on."""
    if response.status_code in RETRY_STATUSES:
        response.raise_for_status()


def make_http_client(max_attempts: int = 4, max_wait: float = 40.0) -> httpx2.AsyncClient:
    """HTTP client that retries 429/5xx, honouring Retry-After and otherwise backing off exponentially.

    Free tiers enforce per-minute limits; waiting a few seconds is usually enough.
    """
    transport = AsyncHTTPX2TenacityTransport(
        config=RetryConfig(
            retry=retry_if_exception_type(httpx2.HTTPStatusError),
            wait=wait_retry_after(max_wait=max_wait),
            stop=stop_after_attempt(max_attempts),
            reraise=True,
        ),
        validate_response=raise_for_retryable_status,
    )
    return httpx2.AsyncClient(transport=transport, timeout=httpx2.Timeout(60.0, connect=10.0))


def make_model(settings: Settings) -> Model:
    """Any OpenAI-compatible endpoint: OpenAI, Azure OpenAI, Gemini, Hugging Face router, vLLM, Ollama.

    If ``llm_fallback_models`` is set, wrap the models in a FallbackModel so an overloaded or rate-limited
    primary model (HTTP 429/503) does not fail the request.
    """
    provider = OpenAIProvider(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key.get_secret_value() or "not-needed",
        http_client=make_http_client(max_attempts=settings.llm_max_attempts),
    )
    model_settings = ModelSettings(temperature=settings.llm_temperature)
    names = [settings.llm_model] + [m.strip() for m in settings.llm_fallback_models.split(",") if m.strip()]
    models = [OpenAIChatModel(name, provider=provider, settings=model_settings) for name in names]
    return models[0] if len(models) == 1 else FallbackModel(*models)
