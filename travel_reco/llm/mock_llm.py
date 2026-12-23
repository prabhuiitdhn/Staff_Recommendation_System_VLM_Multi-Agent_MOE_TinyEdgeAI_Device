"""Offline, deterministic 'LLM'. It reads the same prompts a real model would, so the whole prompt path is exercised."""
from __future__ import annotations

import json
import re

from .base import BaseLLM
from .templating import render_answer, render_itinerary, render_note, render_verdict


def _between(text: str, tag: str) -> str:
    m = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.S)
    return m.group(1).strip() if m else ""


class MockLLM(BaseLLM):
    name = "mock"

    def complete(self, system: str, user: str, *, json_mode: bool = False) -> str:
        task = (re.search(r"TASK:\s*(\w+)", system) or [None, ""])[1]
        if task == "intent_extraction":
            from ..agents.intent_rules import extract_intent_rules  # lazy: avoids import cycle
            return json.dumps(extract_intent_rules(_between(user, "user_query")))
        facts = json.loads(_between(user, "facts") or "{}")
        if task == "expert_note":
            return render_note(facts)
        if task == "itinerary_narrative":
            return render_itinerary(facts)
        if task == "final_answer":
            return render_answer(facts)
        if task == "debate_turn":
            return facts.get("claim", "")
        if task == "debate_verdict":
            return render_verdict(facts)
        return ""
