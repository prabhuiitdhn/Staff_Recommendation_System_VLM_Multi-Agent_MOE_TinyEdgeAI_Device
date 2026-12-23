"""Intent agent: LLM turns free text into a validated Intent. Rules are the safety net and the number cross-check."""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np

from ..config import Settings
from ..constants import CURRENCY_TO_EUR, ORIGINS, THEMES
from ..data.catalog import DESTINATIONS
from ..llm import LLMRouter, extract_json
from ..logging_utils import Trace
from ..prompts import intent_prompt
from ..schemas import Intent, TripRequest
from .intent_rules import DEST_NAMES, extract_intent_rules

log = logging.getLogger("agent.intent")
DEFAULT_MONTH = 6
_NAME_TO_ID = {d[1].lower(): d[0] for d in DESTINATIONS} | DEST_NAMES


def _clean_llm(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Schema-check an LLM answer; drop anything with the wrong type instead of trusting it."""
    def num(x):
        return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None
    out = {
        "themes": [t for t in raw.get("themes", []) if t in THEMES] if isinstance(raw.get("themes"), list) else [],
        "avoid_themes": [t for t in raw.get("avoid_themes", []) if t in THEMES] if isinstance(raw.get("avoid_themes"), list) else [],
        "avoid_cities": [c for c in raw.get("avoid_cities", []) if isinstance(c, str)] if isinstance(raw.get("avoid_cities"), list) else [],
        "budget_amount": num(raw.get("budget_amount")),
        "budget_currency": raw.get("budget_currency") if raw.get("budget_currency") in CURRENCY_TO_EUR else None,
        "days": int(raw["days"]) if num(raw.get("days")) else None,
        "month": int(raw["month"]) if num(raw.get("month")) else None,
        "travelers": int(raw["travelers"]) if num(raw.get("travelers")) else None,
        "origin": raw.get("origin") if raw.get("origin") in ORIGINS else None,
        "max_flight_hours": num(raw.get("max_flight_hours")),
        "cost_sensitivity": num(raw.get("cost_sensitivity")) if num(raw.get("cost_sensitivity")) is not None else 0.5,
        "hotel_pref": raw.get("hotel_pref") if raw.get("hotel_pref") in ("budget", "mid", "luxury") else None,
    }
    return out


class IntentAgent:
    def __init__(self, router: LLMRouter, analyzer, settings: Settings):
        self.router, self.analyzer, self.settings = router, analyzer, settings

    def run(self, text: str, req: TripRequest, store, trace: Trace) -> Intent:
        rules = extract_intent_rules(text)
        raw, source = None, "llm"
        system, user = intent_prompt(text)
        try:
            out = self.router.for_agent("intent").complete(system, user, json_mode=True)
            trace.add_prompt("intent", system, user, out)
            parsed = extract_json(out)
            raw = _clean_llm(parsed) if parsed else None
        except Exception as e:  # network/model failures must never break the request
            log.warning("intent LLM failed (%s); using rules", e)
        if raw is None:
            raw, source = rules, "rules"
        else:
            # deterministic cross-check: numbers the LLM omitted are filled from regex rules
            for k in ("budget_amount", "budget_currency", "days", "month", "travelers", "origin", "max_flight_hours"):
                if raw.get(k) is None and rules.get(k) is not None:
                    raw[k] = rules[k]
            if rules["avoid_cities"] and not raw["avoid_cities"]:
                raw["avoid_cities"] = rules["avoid_cities"]
        raw["same_price"] = rules["same_price"]               # deterministic flag, never left to the LLM
        return self._to_intent(raw, req, store, source)

    def _to_intent(self, raw: Dict[str, Any], req: TripRequest, store, source: str) -> Intent:
        uid = req.user_id
        known_user = uid is not None and uid in store.users.index
        origin = req.origin or raw.get("origin") or (store.user_origin(uid) if known_user else "AMS")
        cur = raw.get("budget_currency") or ORIGINS.get(origin, ORIGINS["AMS"])[4]
        budget = req.budget_eur
        if budget is None and raw.get("budget_amount"):
            budget = float(raw["budget_amount"]) * CURRENCY_TO_EUR[cur]
        month = req.month or raw.get("month")
        warnings = []
        if month is None:
            month = DEFAULT_MONTH
            warnings.append("no travel month given; assumed June")
        travelers = req.travelers or raw.get("travelers") or (store.user_travelers(uid) if known_user else 1)
        order = raw.get("themes", [])
        weights = {t: 1.0 / (i + 1) for i, t in enumerate(order)}
        total = sum(weights.values())
        weights = {t: w / total for t, w in weights.items()} if total else {}
        avoid_ids = [_NAME_TO_ID[c.lower()] for c in raw.get("avoid_cities", []) if c.lower() in _NAME_TO_ID]
        intent = Intent(themes=weights, avoid_themes=list(raw.get("avoid_themes", [])), avoid_dests=avoid_ids,
                        budget_eur=budget, days=req.days or raw.get("days") or 5, month=int(month),
                        travelers=int(travelers), origin=origin, max_flight_hours=raw.get("max_flight_hours"),
                        cost_sensitivity=float(raw.get("cost_sensitivity", 0.5)), hotel_pref=raw.get("hotel_pref"),
                        warnings=warnings, source=source)
        if req.all_images():
            ev = self.analyzer.analyze_many(req.all_images())
            intent.image_vibe, intent.image_objects = ev.vibe, ev.objects
            intent.image_captions = [c for c in ev.caption.split(" | ") if c]
            intent.reference_dests = {d: c for d, c in ev.reference.items() if d in store.dests and c >= 0.3}
            if intent.reference_dests:
                a = max(intent.reference_dests, key=intent.reference_dests.get)
                intent.warnings.append(f"your photo looks like {store.dests[a].city} "
                                       f"(confidence {intent.reference_dests[a]:.0%})")
            if not intent.themes:
                if intent.reference_dests:
                    top = np.argsort(-store.theme_matrix[store.idx[a]])[:2]
                    top = [THEMES[i] for i in top]
                else:
                    top = sorted(ev.vibe, key=ev.vibe.get, reverse=True)[:2]
                intent.themes = {t: (0.6 if i == 0 else 0.4) for i, t in enumerate(top)}
        intent.same_price = bool(raw.get("same_price"))
        return intent
