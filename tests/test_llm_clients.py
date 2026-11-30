"""LLM provider clients with the SDK transport replaced: no network, no real keys."""

from types import SimpleNamespace

import httpx2
import openai
import pytest

from document_search.config import ENV_FILE, PROJECT_ROOT, Settings
from document_search.generation import (
    AnthropicClient,
    GeminiClient,
    LLMError,
    OpenAIClient,
    build_llm_client,
)

_REQUEST = httpx2.Request("POST", "https://api.openai.com/v1/chat/completions")


def _status_error(cls, status: int, code: str | None = None):
    body = {"code": code} if code else None
    return cls("error", response=httpx2.Response(status, request=_REQUEST), body=body)


def _reply(content: str | None, refusal: str | None = None, finish_reason: str = "stop"):
    message = SimpleNamespace(content=content, refusal=refusal)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish_reason)])


class FakeCompletions:
    def __init__(self, result=None, error: Exception | None = None) -> None:
        self.result, self.error, self.kwargs = result, error, None

    def create(self, **kwargs):
        self.kwargs = kwargs
        if self.error:
            raise self.error
        return self.result


def _openai(model: str = "gpt-6-luna", **fake) -> tuple[OpenAIClient, FakeCompletions]:
    client = OpenAIClient(api_key="sk-test", model=model, max_tokens=123, timeout_s=5)
    completions = FakeCompletions(**fake)
    client._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return client, completions


def test_openai_success_sends_limits_and_messages():
    client, fake = _openai(result=_reply("Ответ [1]."))
    assert client.complete("system", "user") == "Ответ [1]."
    assert fake.kwargs["model"] == "gpt-6-luna"
    assert fake.kwargs["max_completion_tokens"] == 123
    assert fake.kwargs["reasoning_effort"] == "low"
    assert [m["role"] for m in fake.kwargs["messages"]] == ["system", "user"]


def test_openai_client_configures_timeout_and_retries():
    client = OpenAIClient(api_key="sk-test", timeout_s=7)
    assert client._client.max_retries == 2
    assert client._client.timeout == 7


def test_openai_legacy_model_skips_reasoning_effort():
    client, fake = _openai(model="gpt-4o-mini", result=_reply("ok"))
    client.complete("s", "u")
    assert "reasoning_effort" not in fake.kwargs


@pytest.mark.parametrize(
    "error, code",
    [
        (_status_error(openai.AuthenticationError, 401), "auth"),
        (_status_error(openai.RateLimitError, 429), "rate_limit"),
        (_status_error(openai.RateLimitError, 429, "insufficient_quota"), "quota"),
        (_status_error(openai.NotFoundError, 404), "model"),
        (_status_error(openai.InternalServerError, 500), "api"),
        (openai.APIConnectionError(request=_REQUEST), "network"),
        (openai.APITimeoutError(request=_REQUEST), "network"),
    ],
)
def test_openai_errors_map_to_codes(error, code):
    client, _ = _openai(error=error)
    with pytest.raises(LLMError) as info:
        client.complete("s", "u")
    assert info.value.code == code
    assert "sk-test" not in str(info.value)


@pytest.mark.parametrize(
    "reply, code",
    [(_reply(None, refusal="no"), "refusal"), (_reply("", finish_reason="length"), "empty")],
)
def test_openai_refusal_and_empty_reply(reply, code):
    client, _ = _openai(result=reply)
    with pytest.raises(LLMError) as info:
        client.complete("s", "u")
    assert info.value.code == code


def test_build_llm_client_selects_provider():
    common = {"model": "m", "effort": "low", "max_tokens": 10, "timeout_s": 1.0}
    assert isinstance(build_llm_client("openai", "k", **common), OpenAIClient)
    assert isinstance(build_llm_client("anthropic", "k", **common), AnthropicClient)
    assert build_llm_client("none", "k", **common) is None
    assert build_llm_client("openai", None, **common) is None


def _settings(**values) -> Settings:
    return Settings(_env_file=None, **values)


def test_settings_pick_key_and_default_model_per_provider():
    s = _settings(llm_provider="openai", openai_api_key=" sk-o ", anthropic_api_key="sk-a")
    assert s.llm_api_key() == "sk-o" and s.resolved_llm_model == "gpt-6-luna"
    s = _settings(llm_provider="anthropic", anthropic_api_key="sk-a", llm_model="claude-x")
    assert s.llm_api_key() == "sk-a" and s.resolved_llm_model == "claude-x"
    assert _settings(llm_provider="openai", openai_api_key="  ").llm_api_key() is None
    assert _settings(llm_provider="none", openai_api_key="sk-o").llm_api_key() is None


def test_env_file_and_data_dir_resolve_from_project_root(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # a different working directory must not matter
    assert ENV_FILE == PROJECT_ROOT / ".env"
    assert (PROJECT_ROOT / "pyproject.toml").exists()
    assert _settings().data_dir == PROJECT_ROOT / "data"
    assert _settings(data_dir=tmp_path).data_dir == tmp_path


def test_env_file_values_are_loaded(tmp_path):
    env = tmp_path / ".env"
    env.write_text("LLM_PROVIDER=anthropic\nANTHROPIC_API_KEY=sk-from-file\n", encoding="utf-8")
    s = Settings(_env_file=env)
    assert s.llm_provider == "anthropic" and s.llm_api_key() == "sk-from-file"
    assert "sk-from-file" not in repr(s)


def test_openai_records_usage_and_sends_temperature_to_legacy_models():
    reply = _reply("ok [1]")
    reply.usage = SimpleNamespace(prompt_tokens=812, completion_tokens=57)
    client, fake = _openai(model="gpt-4o-mini", result=reply)
    client.temperature = 0.0
    client.complete("s", "u")
    assert fake.kwargs["temperature"] == 0.0
    assert client.last_usage == {"input_tokens": 812, "output_tokens": 57}


def test_openai_reasoning_model_gets_no_temperature():
    client = build_llm_client("openai", "sk-test", "gpt-6-luna", "low", 10, 1.0, temperature=0.0)
    assert client.temperature is None
    client._client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions(_reply("x"))))
    client.complete("s", "u")
    assert "temperature" not in client._client.chat.completions.kwargs
    assert client.last_usage is None  # the reply carried no usage


def test_openai_default_sends_no_temperature():
    client, fake = _openai(model="gpt-4o-mini", result=_reply("ok"))
    client.complete("s", "u")
    assert "temperature" not in fake.kwargs


def test_build_llm_client_passes_temperature():
    client = build_llm_client("openai", "sk-test", "gpt-4o-mini", "low", 10, 1.0, temperature=0.0)
    assert client.temperature == 0.0


def _gemini(**fake) -> tuple[GeminiClient, FakeCompletions]:
    client = GeminiClient(api_key="g-test", model="gemini-flash-latest", temperature=0.0)
    completions = FakeCompletions(**fake)
    client._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return client, completions


def test_gemini_reuses_openai_sdk_with_the_gemini_base_url():
    client = build_llm_client("gemini", "g-test", "gemini-flash-latest", "low", 10, 1.0)
    assert isinstance(client, GeminiClient) and client.provider == "gemini"
    assert str(client._client.base_url) == (
        "https://generativelanguage.googleapis.com/v1beta/openai/"
    )
    assert client._client.max_retries == 2


def test_gemini_sends_temperature_and_a_supported_effort():
    reply = _reply("Ответ [1].")
    reply.usage = SimpleNamespace(prompt_tokens=10, completion_tokens=3)
    client, fake = _gemini(result=reply)
    client.effort = "max"
    assert client.complete("s", "u") == "Ответ [1]."
    assert fake.kwargs["temperature"] == 0.0
    assert fake.kwargs["reasoning_effort"] == "high"
    assert client.last_usage == {"input_tokens": 10, "output_tokens": 3}


@pytest.mark.parametrize(
    "error, code",
    [
        (_status_error(openai.AuthenticationError, 401), "auth"),
        (_status_error(openai.RateLimitError, 429), "rate_limit"),
        (_status_error(openai.NotFoundError, 404), "model"),
    ],
)
def test_gemini_errors_map_to_codes_and_name_gemini(error, code):
    client, _ = _gemini(error=error)
    with pytest.raises(LLMError) as info:
        client.complete("s", "u")
    assert info.value.code == code and "Gemini" in str(info.value)
    assert "g-test" not in str(info.value)


def test_settings_pick_the_gemini_key_and_default_model():
    s = _settings(llm_provider="gemini", gemini_api_key=" g-key ", openai_api_key="sk-o")
    assert s.llm_api_key() == "g-key" and s.resolved_llm_model == "gemini-flash-latest"


def test_daily_quota_429_is_quota_not_a_retryable_rate_limit():
    body = {"message": "Generate content requests per day limit exceeded on Free Tier."}
    error = openai.RateLimitError(
        "Quota exceeded: requests per day limit exceeded on Free Tier.",
        response=httpx2.Response(429, request=_REQUEST),
        body=body,
    )
    client, _ = _gemini(error=error)
    with pytest.raises(LLMError) as info:
        client.complete("s", "u")
    assert info.value.code == "quota"


def test_build_llm_client_passes_sdk_max_retries():
    gemini = build_llm_client("gemini", "g-test", "m", "low", 10, 60.0, max_retries=0)
    assert gemini._client.max_retries == 0 and gemini._client.timeout == 60.0
    anthropic = build_llm_client("anthropic", "k", "m", "low", 10, 1.0, max_retries=0)
    assert anthropic._client.max_retries == 0
    assert build_llm_client("openai", "k", "m", "low", 10, 1.0)._client.max_retries == 2
