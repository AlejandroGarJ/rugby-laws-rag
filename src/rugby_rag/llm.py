"""LLM access behind one tiny interface: ``complete(system, user) -> text``.

RAG needs a single call per question (retrieval is done by our code, not by
the model), so there is no tool loop here. Three backends:

* OpenAI-compatible APIs: Groq's free tier for the public demo (also
  OpenRouter, Gemini's OpenAI endpoint, ...).
* Ollama: open models on your own machine, free and offline.
* Anthropic: Claude, through the official SDK.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Protocol


class LLMClient(Protocol):
    model: str

    def complete(self, system: str, user: str, *, max_tokens: int = 1500) -> str: ...


@dataclass
class OpenAICompatibleClient:
    model: str = "openai/gpt-oss-120b"
    base_url: str = "https://api.groq.com/openai/v1"
    api_key: str = ""
    timeout_s: float = 60.0
    max_retries: int = 3  # on 429: free tiers have per-minute token limits
    # Reasoning models (gpt-oss) spend completion tokens thinking before they
    # answer; "low" keeps latency down and leaves room for the visible answer.
    reasoning_effort: str = "low"
    # On Groq each model has its own daily quota. When the main model's runs
    # out, use this one for a while instead of failing ("" = no fallback).
    fallback_model: str = ""
    fallback_minutes: float = 15.0
    _fallback_until: float = field(default=0.0, repr=False)

    @property
    def active_model(self) -> str:
        """The model answering right now (the fallback while it is in use)."""
        if self.fallback_model and time.monotonic() < self._fallback_until:
            return self.fallback_model
        return self.model

    def _payload(self, model: str, system: str, user: str, max_tokens: int) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0,
            "max_tokens": max_tokens,
        }
        if self.reasoning_effort and "gpt-oss" in model:
            payload["reasoning_effort"] = self.reasoning_effort
        elif "qwen3" in model:  # instruct mode: no thinking tokens
            payload["reasoning_effort"] = "none"
        return payload

    def complete(self, system: str, user: str, *, max_tokens: int = 1500) -> str:
        import httpx

        model = self.active_model
        payload = self._payload(model, system, user, max_tokens)
        url = f"{self.base_url.rstrip('/')}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        for attempt in range(self.max_retries + 1):
            response = httpx.post(url, json=payload, headers=headers, timeout=self.timeout_s)
            if response.status_code != 429 or attempt == self.max_retries:
                break
            daily = re.search(r"per day|\((?:TPD|RPD)\)", response.text, re.I)
            if daily and self.fallback_model and model != self.fallback_model:
                # Waiting won't help until tomorrow: switch to the other quota.
                self._fallback_until = time.monotonic() + self.fallback_minutes * 60
                model = self.fallback_model
                payload = self._payload(model, system, user, max_tokens)
                continue
            time.sleep(min(float(response.headers.get("retry-after", "5") or 5), 30))
        if response.is_error:  # say which limit was hit (per minute or per day)
            raise httpx.HTTPStatusError(
                f"{response.status_code} from {self.base_url}: {response.text[:300]}",
                request=response.request,
                response=response,
            )
        message = response.json()["choices"][0]["message"]
        return (message.get("content") or "").strip()


@dataclass
class OllamaClient:
    model: str = "qwen3:8b"
    base_url: str = "http://localhost:11434"
    timeout_s: float = 300.0
    num_ctx: int = 8192

    def complete(self, system: str, user: str, *, max_tokens: int = 1500) -> str:
        import httpx

        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            "think": False,
            "options": {"temperature": 0, "num_ctx": self.num_ctx, "num_predict": max_tokens},
        }
        response = httpx.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout_s)
        response.raise_for_status()
        return (response.json().get("message", {}).get("content") or "").strip()


@dataclass
class AnthropicClient:
    model: str = "claude-opus-5-5"
    effort: str = "low"  # a grounded answer from given text needs little reasoning
    _client: Any = field(default=None, repr=False)

    def __post_init__(self) -> None:
        import anthropic

        # Credentials: ANTHROPIC_API_KEY, or a profile from `ant auth login`.
        self._client = self._client or anthropic.Anthropic()

    def complete(self, system: str, user: str, *, max_tokens: int = 1500) -> str:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max(max_tokens, 4000),  # room for thinking + answer
            "system": system,
            "messages": [{"role": "user", "content": user}],
            "output_config": {"effort": self.effort},
        }
        if "haiku" in self.model:  # no server-side refusal fallback on Haiku
            response = self._client.messages.create(**kwargs)
        else:
            response = self._client.beta.messages.create(
                **kwargs, betas=["server-side-fallback-2026-07-01"], fallbacks="default"
            )
        return "".join(b.text for b in response.content if b.type == "text").strip()


def make_llm(
    model: str,
    *,
    provider: str = "auto",
    openai_base_url: str = "",
    openai_api_key: str = "",
    ollama_url: str = "http://localhost:11434",
    fallback_model: str = "",
) -> LLMClient:
    if provider == "auto":
        if model.startswith("claude-"):
            provider = "anthropic"
        elif openai_base_url:
            provider = "openai"
        else:
            provider = "ollama"
    if provider == "anthropic":
        return AnthropicClient(model=model)
    if provider == "openai":
        return OpenAICompatibleClient(
            model=model, base_url=openai_base_url, api_key=openai_api_key, fallback_model=fallback_model
        )
    if provider == "ollama":
        return OllamaClient(model=model, base_url=ollama_url)
    raise ValueError(f"Unknown LLM_PROVIDER: {provider!r}")
