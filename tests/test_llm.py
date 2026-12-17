from pydantic import SecretStr
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.openai import OpenAIChatModel

from agentic_rag.config import Settings
from agentic_rag.llm import make_model


def test_single_model():
    model = make_model(Settings(llm_api_key=SecretStr("k"), llm_model="m1"))
    assert isinstance(model, OpenAIChatModel)
    assert model.model_name == "m1"


def test_fallback_models():
    model = make_model(Settings(llm_api_key=SecretStr("k"), llm_model="m1", llm_fallback_models="m2, m3,"))
    assert isinstance(model, FallbackModel)
    assert [m.model_name for m in model.models] == ["m1", "m2", "m3"]


def test_retryable_statuses_raise_and_others_pass():
    import httpx2 as httpx
    import pytest

    from agentic_rag.llm import raise_for_retryable_status

    req = httpx.Request("POST", "https://x/v1/chat/completions")
    for code in (429, 503):
        with pytest.raises(httpx.HTTPStatusError):
            raise_for_retryable_status(httpx.Response(code, request=req))
    for code in (200, 400, 401, 404):
        raise_for_retryable_status(httpx.Response(code, request=req))


async def test_client_retries_after_rate_limit():
    import httpx2 as httpx

    from agentic_rag.llm import make_http_client

    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) < 3:
            return httpx.Response(429, headers={"retry-after": "0"})
        return httpx.Response(200, json={"ok": True})

    client = make_http_client(max_attempts=4, max_wait=0.01)
    client._transport.wrapped = httpx.MockTransport(handler)  # type: ignore[attr-defined]
    response = await client.post("https://x/v1/chat/completions")
    assert response.status_code == 200
    assert len(calls) == 3


def test_max_attempts_setting_reaches_retry_policy(monkeypatch):
    from agentic_rag.config import Settings
    from agentic_rag.llm import make_model

    monkeypatch.setenv("RAG_LLM_MAX_ATTEMPTS", "2")
    model = make_model(Settings(llm_api_key="x", llm_model="m"))
    transport = model.client._client._transport  # type: ignore[attr-defined]
    assert transport.config["stop"].max_attempt_number == 2
