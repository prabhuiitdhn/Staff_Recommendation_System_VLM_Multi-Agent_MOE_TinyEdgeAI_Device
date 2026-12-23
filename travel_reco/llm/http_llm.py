"""HTTP backends: Ollama (/api/chat) and any OpenAI-compatible server (OpenAI, vLLM, LM Studio, llama.cpp)."""
from __future__ import annotations

import logging
import os
import time

import httpx

from .base import BaseLLM, LLMError

log = logging.getLogger("llm.http")


class OllamaLLM(BaseLLM):
    name = "ollama"

    def __init__(self, model: str, base_url: str = "http://localhost:11434", temperature: float = 0.2,
                 timeout_s: float = 60.0, max_retries: int = 1):
        self.model, self.base_url = model, base_url.rstrip("/")
        self.temperature, self.timeout, self.retries = temperature, timeout_s, max_retries

    def complete(self, system: str, user: str, *, json_mode: bool = False) -> str:
        body = {"model": self.model, "stream": False,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "options": {"temperature": self.temperature}}
        if json_mode:
            body["format"] = "json"
        for attempt in range(self.retries + 1):
            try:
                r = httpx.post(f"{self.base_url}/api/chat", json=body, timeout=self.timeout)
                r.raise_for_status()
                return r.json()["message"]["content"]
            except (httpx.HTTPError, KeyError, ValueError) as e:
                log.warning("ollama call failed (attempt %d): %s", attempt + 1, e)
                time.sleep(0.5)
        raise LLMError(f"Ollama unreachable or failed for model {self.model} at {self.base_url}")


class OpenAICompatLLM(BaseLLM):
    name = "openai"

    def __init__(self, model: str, base_url: str = "https://api.openai.com", api_key_env: str = "OPENAI_API_KEY",
                 temperature: float = 0.2, timeout_s: float = 60.0, max_retries: int = 1):
        self.model, self.base_url = model, base_url.rstrip("/")
        self.key = os.getenv(api_key_env, "")
        self.temperature, self.timeout, self.retries = temperature, timeout_s, max_retries

    def complete(self, system: str, user: str, *, json_mode: bool = False) -> str:
        body = {"model": self.model, "temperature": self.temperature,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        for attempt in range(self.retries + 1):
            try:
                r = httpx.post(f"{self.base_url}/v1/chat/completions", json=body, headers=headers, timeout=self.timeout)
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"]
            except (httpx.HTTPError, KeyError, ValueError) as e:
                log.warning("openai-compatible call failed (attempt %d): %s", attempt + 1, e)
                time.sleep(0.5)
        raise LLMError(f"OpenAI-compatible endpoint failed for model {self.model}")
