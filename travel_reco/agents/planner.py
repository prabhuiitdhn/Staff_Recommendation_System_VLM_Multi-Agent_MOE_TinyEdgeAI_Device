"""Planner agent: greedy knapsack of activities per day (deterministic), narrated by an LLM."""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from ..constants import THEME_IDX
from ..prompts import narrative_prompt
from ..schemas import CostQuote, Intent
from ..llm import LLMRouter
from ..llm.templating import render_itinerary
from ..logging_utils import Trace

MAX_HOURS_PER_DAY = 8
MAX_ACTIVITIES_PER_DAY = 2


class PlannerAgent:
    def __init__(self, router: LLMRouter):
        self.router = router

    def plan(self, dest_id: str, intent: Intent, quote: CostQuote, interest_vec: np.ndarray, store) -> Dict[str, Any]:
        acts = store.activities[store.activities.dest_id == dest_id]
        spare = max(0.0, intent.budget_eur - quote.total_eur) if intent.budget_eur else 1e9
        cand = []
        for a in acts.itertuples():
            value = float(interest_vec[THEME_IDX[a.theme]]) + 0.02
            cand.append((value / (a.cost_eur * intent.travelers + 10), a))
        cand.sort(key=lambda x: -x[0])
        days: List[Dict[str, Any]] = [{"day": i + 1, "activities": [], "hours": 0} for i in range(intent.days)]
        extra = 0.0
        for _, a in cand:
            cost = a.cost_eur * intent.travelers
            if extra + cost > spare:
                continue
            slot = next((d for d in days if len(d["activities"]) < MAX_ACTIVITIES_PER_DAY
                         and d["hours"] + a.hours <= MAX_HOURS_PER_DAY), None)
            if slot is None:
                continue
            slot["activities"].append({"name": a.name, "theme": a.theme, "cost_eur": round(cost, 1), "hours": a.hours})
            slot["hours"] += a.hours
            extra += cost
        days = [d for d in days if d["activities"]]
        return {"days": days, "extra_cost_eur": round(extra, 1)}

    def narrate(self, city: str, plan: Dict[str, Any], trace: Trace) -> str:
        facts = {"city": city, "itinerary": [{"day": d["day"], "activities": d["activities"]} for d in plan["days"]]}
        system, user = narrative_prompt(facts)
        try:
            out = self.router.for_agent("planner").complete(system, user).strip()
            trace.add_prompt("planner", system, user, out)
            return out or render_itinerary(facts)
        except Exception:
            return render_itinerary(facts)
