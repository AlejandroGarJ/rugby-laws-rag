import httpx
import pytest

from rugby_rag.config import Settings
from rugby_rag.factory import llm_from_settings, rewrite_llm_from_settings
from rugby_rag.llm import OpenAICompatibleClient


def ok(text="ok"):
    return httpx.Response(
        200, json={"choices": [{"message": {"content": text}}]}, request=httpx.Request("POST", "http://x")
    )


DAILY = httpx.Response(
    429,
    text="Rate limit reached for model `openai/gpt-oss-120b` on tokens per day (TPD): Limit 200000",
    headers={"retry-after": "3600"},
    request=httpx.Request("POST", "http://x"),
)


def test_reasoning_params_per_model(monkeypatch):
    sent = []
    monkeypatch.setattr(httpx, "post", lambda url, json, headers, timeout: sent.append(json) or ok())
    OpenAICompatibleClient(model="openai/gpt-oss-120b").complete("s", "u")
    OpenAICompatibleClient(model="qwen/qwen3.8-27b").complete("s", "u")
    assert sent[0]["reasoning_effort"] == "low"
    assert sent[1]["reasoning_effort"] == "none"


def test_daily_limit_switches_to_fallback(monkeypatch):
    sent = []

    def post(url, json, headers, timeout):
        sent.append(json["model"])
        return DAILY if json["model"] == "openai/gpt-oss-120b" else ok()

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr("time.sleep", lambda s: pytest.fail("must not wait for a daily limit"))
    llm = OpenAICompatibleClient(fallback_model="qwen/qwen3.8-27b")
    assert llm.complete("s", "u") == "ok"
    assert llm.active_model == "qwen/qwen3.8-27b"
    llm.complete("s", "u")  # straight to the fallback while the quota is out
    assert sent == ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "qwen/qwen3.8-27b"]


def test_daily_limit_without_fallback_still_fails(monkeypatch):
    monkeypatch.setattr(httpx, "post", lambda url, json, headers, timeout: DAILY)
    monkeypatch.setattr("time.sleep", lambda s: None)
    with pytest.raises(httpx.HTTPStatusError, match="per day"):
        OpenAICompatibleClient().complete("s", "u")


def test_settings_wire_rewrite_and_fallback_models():
    s = Settings(
        _env_file=None,
        llm_model="openai/gpt-oss-120b",
        openai_base_url="https://api.groq.com/openai/v1",
        rewrite_model="openai/gpt-oss-20b",
        llm_fallback_model="qwen/qwen3.8-27b",
    )
    answer, rewrite = llm_from_settings(s), rewrite_llm_from_settings(s)
    assert answer.model == "openai/gpt-oss-120b" and answer.fallback_model == "qwen/qwen3.8-27b"
    assert rewrite.model == "openai/gpt-oss-20b" and rewrite.fallback_model == ""
    # Judge (explicit model) gets no fallback either: it would mix models in a benchmark.
    assert llm_from_settings(s, "openai/gpt-oss-20b").fallback_model == ""
