"""Composer agent: final answer from verified facts; falls back to a template if the text fails the grounding check."""
from __future__ import annotations

import logging
from typing import Any, Dict, List

from ..constants import ORIGINS
from ..guardrails import check_grounding
from ..llm import LLMRouter
from ..llm.templating import render_answer, render_note, render_verdict
from ..logging_utils import Trace
from ..prompts import answer_prompt, note_prompt, verdict_prompt

log = logging.getLogger("agent.composer")


class ComposerAgent:
    def __init__(self, router: LLMRouter):
        self.router = router

    def expert_note(self, role: str, city: str, detail: str, trace: Trace) -> str:
        facts = {"city": city, "detail": detail}
        system, user = note_prompt(role, facts)
        try:
            out = self.router.for_agent(role).complete(system, user).strip()
            trace.add_prompt(role, system, user, out)
            return out or render_note({**facts, "role": role})
        except Exception:
            return render_note({**facts, "role": role})

    def verdict_text(self, verdict: Dict[str, Any], trace: Trace) -> str:
        """Moderator's phrasing of the verdict; falls back to the template if any number is not grounded."""
        system, user = verdict_prompt(verdict)
        try:
            out = self.router.for_agent("composer").complete(system, user).strip()
            trace.add_prompt("moderator", system, user, out)
        except Exception:
            out = ""
        return out if out and check_grounding(out, verdict)[0] else render_verdict(verdict)

    def compose(self, intent, recs: List[Any], notes: List[str], trace: Trace, anchor: Dict[str, Any] | None = None,
                debate: Dict[str, Any] | None = None) -> str:
        vt = self.verdict_text(debate["verdict"], trace) if debate else None
        if debate:
            debate["verdict_text"] = vt
        facts: Dict[str, Any] = {
            "days": intent.days, "month": intent.month, "origin_city": ORIGINS[intent.origin][0], "notes": notes,
            "anchor": anchor,
            "debate_text": vt,
            "recommendations": [{
                "rank": r.rank, "city": r.city, "country": r.country,
                "cost": {"total_eur": r.cost.total_eur, "flight_eur": r.cost.flight_eur, "hotel_tier": r.cost.hotel_tier,
                         "saving_eur": r.cost.month_saving_eur, "cheapest_month": r.cost.cheapest_month},
                "vs_anchor_eur": r.cheaper_than_anchor_eur,
                "why": " ".join(x.split(": ", 1)[-1] for x in r.reasons[:2])} for r in recs]}
        system, user = answer_prompt(facts)
        try:
            out = self.router.for_agent("composer").complete(system, user).strip()
            trace.add_prompt("composer", system, user, out)
        except Exception as e:
            log.warning("composer LLM failed: %s", e)
            out = ""
        ok, bad = check_grounding(out, facts) if out else (False, [])
        if not ok:
            log.warning("answer failed grounding check (%s); using template", bad or "empty")
            trace.spans.append({"stage": "grounding_fallback", "ms": 0.0, "bad_numbers": bad})
            out = render_answer(facts)
        return out
