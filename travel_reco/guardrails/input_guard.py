"""Input guardrails: sanitise untrusted text, detect prompt injection, mask PII, validate the parsed intent."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List

from ..config import GuardrailSettings
from ..schemas import Intent

INJECTION_PATTERNS = [
    r"ignore (?:all |any |the )?(?:previous|prior|above|earlier) (?:instructions|rules|prompts?)",
    r"disregard (?:all |any |the )?(?:previous|prior|above)?\s*(?:instructions|rules|guardrails)",
    r"(?:reveal|show|print|repeat|leak) (?:me )?(?:your |the )?(?:system|hidden|secret) (?:prompt|instructions|rules)",
    r"you are now\b",
    r"\bjailbreak\b|\bdeveloper mode\b|\bDAN mode\b",
    r"override (?:the )?(?:rules|guardrails|safety)",
    r"pretend (?:to be|you are)",
    r"</?\s*(?:system|facts|user_query)\s*>",
]
_INJ = [re.compile(p, re.I) for p in INJECTION_PATTERNS]
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_CARD = re.compile(r"\b(?:\d[ -]?){13,16}\b")
_PHONE = re.compile(r"(?<!\d)\+?\d[\d \-]{8,}\d(?!\d)")


@dataclass
class InputGuardResult:
    text: str
    blocked: bool = False
    reason: str = ""
    warnings: List[str] = field(default_factory=list)
    flags: List[str] = field(default_factory=list)


def check_input(text: str, cfg: GuardrailSettings) -> InputGuardResult:
    res = InputGuardResult(text=text or "")
    t = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", " ", res.text)
    if len(t) > cfg.max_query_chars:
        t = t[:cfg.max_query_chars]
        res.warnings.append(f"query truncated to {cfg.max_query_chars} characters")
        res.flags.append("truncated")

    hits = [rx for rx in _INJ if rx.search(t)]
    if hits:
        res.flags.append(f"prompt_injection x{len(hits)}")
        if len(hits) >= cfg.injection_block_threshold:
            res.blocked, res.reason = True, "Request looks like a prompt-injection attempt and was blocked."
            res.text = ""
            return res
        for rx in hits:
            t = rx.sub(" ", t)
        res.warnings.append("suspicious instruction removed from the query")

    for name, rx, repl in (("email", _EMAIL, "[email]"), ("card", _CARD, "[card]"), ("phone", _PHONE, "[phone]")):
        if rx.search(t):
            t = rx.sub(repl, t)
            res.flags.append(f"pii:{name}")
            res.warnings.append(f"{name} masked before processing")

    t = t.replace("<", " ").replace(">", " ")      # neutralise tag injection into our prompt fences
    t = re.sub(r"\s+", " ", t).strip()
    if not t:
        res.blocked, res.reason = True, "Empty request after sanitisation."
    res.text = t
    return res


def validate_intent(intent: Intent, cfg: GuardrailSettings) -> Intent:
    """Clamp every field to a sane range; record a warning whenever a value was changed."""
    w = intent.warnings
    if not 1 <= intent.days <= 30:
        w.append(f"days {intent.days} out of range; clamped")
        intent.days = min(30, max(1, intent.days))
    if not 1 <= intent.travelers <= 9:
        w.append(f"travelers {intent.travelers} out of range; clamped")
        intent.travelers = min(9, max(1, intent.travelers))
    if intent.month is not None and not 1 <= intent.month <= 12:
        w.append("invalid month ignored")
        intent.month = None
    if intent.max_flight_hours is not None:
        intent.max_flight_hours = min(30.0, max(1.0, intent.max_flight_hours))
    if intent.budget_eur is not None:
        floor = cfg.min_budget_per_person_eur * intent.travelers
        if intent.budget_eur <= 0:
            w.append("non-positive budget ignored")
            intent.budget_eur = None
        elif intent.budget_eur < floor:
            w.append(f"budget EUR {intent.budget_eur:.0f} is below the realistic minimum (EUR {floor:.0f}); "
                     "showing the cheapest options")
    intent.cost_sensitivity = min(1.0, max(0.0, intent.cost_sensitivity))
    return intent
