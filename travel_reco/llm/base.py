"""LLM interface + router. Each agent asks the router for its own backend/model (Ollama, OpenAI-compatible, mock)."""
from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional


class LLMError(RuntimeError):
    pass


class BaseLLM(ABC):
    name = "base"

    @abstractmethod
    def complete(self, system: str, user: str, *, json_mode: bool = False) -> str:
        """Return the model's text answer."""


def extract_json(text: str) -> Optional[Dict[str, Any]]:
    """Parse the first JSON object in a model answer (tolerates ```json fences and chatter)."""
    text = re.sub(r"```(?:json)?", "", text).strip()
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(text)):
        depth += text[i] == "{"
        depth -= text[i] == "}"
        if depth == 0:
            try:
                obj = json.loads(text[start:i + 1])
                return obj if isinstance(obj, dict) else None
            except json.JSONDecodeError:
                return None
    return None
