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
