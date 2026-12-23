"""LLM router: one backend instance per agent, resolved from config (enables a different model per expert)."""
from __future__ import annotations

from typing import Dict

from ..config import LLMSettings
from .base import BaseLLM, LLMError, extract_json
from .mock_llm import MockLLM


class LLMRouter:
    def __init__(self, cfg: LLMSettings):
        self.cfg = cfg
        self._cache: Dict[str, BaseLLM] = {}

    def for_agent(self, agent: str) -> BaseLLM:
        if agent not in self._cache:
            o = {"backend": self.cfg.backend, "model": self.cfg.model, **self.cfg.per_agent.get(agent, {})}
            self._cache[agent] = self._build(o)
        return self._cache[agent]

    def _build(self, o: dict) -> BaseLLM:
        c = self.cfg
        if o["backend"] == "ollama":
            from .http_llm import OllamaLLM
            return OllamaLLM(o["model"], o.get("base_url", c.base_url), c.temperature, c.timeout_s, c.max_retries)
        if o["backend"] == "openai":
            from .http_llm import OpenAICompatLLM
            return OpenAICompatLLM(o["model"], o.get("base_url", "https://api.openai.com"), c.api_key_env,
                                   c.temperature, c.timeout_s, c.max_retries)
        return MockLLM()


__all__ = ["LLMRouter", "BaseLLM", "LLMError", "MockLLM", "extract_json"]
